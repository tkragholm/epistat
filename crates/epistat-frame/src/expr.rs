//! Expressions: a column worked out from the columns of a table.
//!
//! [`col`] names a column and [`lit`] a constant; methods and operators make
//! further expressions of them, and [`Expr::agg`] one value of a group of
//! rows:
//!
//! ```
//! use epistat_core::Table;
//! use epistat_frame::{Agg, Frame, col, len, when};
//!
//! let visits = Table::builder()
//!     .col("person", vec!["a", "a", "b"])
//!     .col("cost", vec![10.0, 5.0, 2.0])
//!     .col("emergency", vec![true, false, false])
//!     .build()?;
//! let people = visits.group_by(
//!     &["person"],
//!     &[
//!         len().alias("visits"),
//!         col("cost").agg(Agg::Sum),
//!         col("cost").filter(col("emergency")).agg(Agg::Sum).alias("emergency_cost"),
//!     ],
//! )?;
//! assert_eq!(people.f64("cost")?.values(), [15.0, 2.0]);
//!
//! let flagged = people.with_columns(&[
//!     when(col("cost").gt(10.0), "high", "low").alias("level"),
//! ])?;
//! assert_eq!(flagged.text("level")?.get(0), Some("high"));
//! # Ok::<(), epistat_frame::Error>(())
//! ```
//!
//! # Kinds
//!
//! Two numbers meet in the kind that holds both: a truth value takes the
//! other's kind, an integer meets an `f64` in `f64`, and two kinds of integer
//! meet in the wider, `i32` and `u32` in `i64`. A `u64` has no such kind with
//! a signed integer, which is an error, as any other pair is.
//!
//! A constant takes the kind of what it meets when that kind holds it, so
//! that `i32 + 1` is an `i32`, and widens it otherwise: `i32 + 0.5` is an
//! `f64`. On its own an integer is an `i32`, or an `i64` when it is larger.
//!
//! [`Agg::Sum`] over rows gives an `i64` of a signed column and a `u64` of an
//! unsigned one, whatever their width, so that a total over many rows does
//! not overflow the kind of its terms. `a + b` of one row keeps the kind the
//! two meet in, and a value it does not hold is an error. The sum of a `u32`
//! column is cast before it meets a signed number.
//!
//! A factor is read as its labels, except that a column named on its own and
//! what [`Agg::First`], [`Agg::Last`], [`Agg::Min`] and [`Agg::Max`] take from
//! it stay a factor.
//!
//! # Nulls and NaN
//!
//! An operation on a null is null, with these exceptions: `and` and `or` are
//! Kleene's, so that null and false is false; [`when`] takes the last branch
//! where its condition is null; [`Expr::is_null`] and [`Expr::fill_null`] ask
//! for the nulls. In a comparison -0.0 equals 0.0, and NaN equals NaN and is
//! greater than every other value.

mod eval;

use std::fmt;
use std::sync::Arc;

use epistat_core::{ColumnKind, Day};

use crate::agg::Agg;

use eval::{Made, Set};
pub(crate) use eval::{evaluate, grouped, met};

/// A constant.
#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    /// Null, of the kind of what it meets.
    Null,
    /// A truth value.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A float.
    Float(f64),
    /// Text.
    Text(String),
    /// A date.
    Date(Day),
}

macro_rules! literals {
    ($($from:ty => $value:ident => $made:expr;)*) => {$(
        impl From<$from> for Literal {
            fn from($value: $from) -> Self {
                $made
            }
        }

        impl From<$from> for Expr {
            fn from(value: $from) -> Self {
                lit(value)
            }
        }
    )*};
}

literals! {
    bool => value => Self::Bool(value);
    i32 => value => Self::Int(value.into());
    u32 => value => Self::Int(value.into());
    i64 => value => Self::Int(value);
    usize => value => Self::Int(i64::try_from(value).expect("a number of things in memory"));
    f64 => value => Self::Float(value);
    &str => value => Self::Text(value.to_owned());
    String => value => Self::Text(value);
    Day => value => Self::Date(value);
}

/// An expression over the columns of a table; see the [module](self).
#[derive(Clone)]
pub struct Expr(Node);

#[derive(Debug, Clone)]
enum Node {
    Column(String),
    Literal(Literal),
    Alias(Box<Node>, String),
    /// A function of the values of a row.
    Call(Fun, Vec<Node>),
    Agg(Agg, Option<Box<Node>>),
    /// The first where the second is true.
    Filter(Box<Node>, Box<Node>),
    Over(Box<Node>, Vec<String>),
    /// A column or a value already worked out.
    Made(Made),
}

/// A function of the values of a row.
#[derive(Debug, Clone)]
enum Fun {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    And,
    Or,
    Not,
    IsNull,
    Round(u32),
    Clip,
    FillNull,
    When,
    Cast { to: ColumnKind, strict: bool },
    IsIn(Arc<Set>),
    Least,
    Trim,
    Upper,
    BlankAsNull,
    Contains(String),
    Year,
    Ln,
}

/// The column called `name`.
#[must_use]
pub fn col(name: impl Into<String>) -> Expr {
    Expr(Node::Column(name.into()))
}

/// The constant `value` on every row.
#[must_use]
pub fn lit(value: impl Into<Literal>) -> Expr {
    Expr(Node::Literal(value.into()))
}

/// A null on every row, of the kind of what it meets.
#[must_use]
pub fn null() -> Expr {
    lit(Literal::Null)
}

/// The number of rows, as [`Agg::Len`].
#[must_use]
pub fn len() -> Expr {
    Expr(Node::Agg(Agg::Len, None))
}

/// `then` where `condition` is true, and `otherwise` where it is false or
/// null.
#[must_use]
pub fn when(condition: Expr, then: impl Into<Expr>, otherwise: impl Into<Expr>) -> Expr {
    call(Fun::When, [condition, then.into(), otherwise.into()])
}

/// The least of the values of a row, nulls skipped and NaN greatest; null
/// where every value is.
#[must_use]
pub fn least(values: impl IntoIterator<Item = Expr>) -> Expr {
    call(Fun::Least, values)
}

fn call(function: Fun, inputs: impl IntoIterator<Item = Expr>) -> Expr {
    Expr(Node::Call(
        function,
        inputs.into_iter().map(|input| input.0).collect(),
    ))
}

macro_rules! binary {
    ($($(#[$doc:meta])* $name:ident => $function:ident;)*) => {$(
        $(#[$doc])*
        #[must_use]
        pub fn $name(self, other: impl Into<Self>) -> Self {
            call(Fun::$function, [self, other.into()])
        }
    )*};
}

impl Expr {
    binary! {
        /// Whether the two are equal.
        eq => Eq;
        /// Whether the two differ.
        not_eq => NotEq;
        /// Whether this is less than `other`.
        lt => Lt;
        /// Whether this is at most `other`.
        lt_eq => LtEq;
        /// Whether this is greater than `other`.
        gt => Gt;
        /// Whether this is at least `other`.
        gt_eq => GtEq;
        /// Whether both are true: false where either is false, else null where
        /// either is null.
        and => And;
        /// Whether either is true: true where either is true, else null where
        /// either is null.
        or => Or;
        /// This with its nulls replaced by the values of `other`.
        fill_null => FillNull;
    }

    /// Whether this lies from `low` to `high`, both included.
    #[must_use]
    pub fn between(self, low: impl Into<Self>, high: impl Into<Self>) -> Self {
        self.clone().gt_eq(low).and(self.lt_eq(high))
    }

    /// Whether this is one of `values`; null where it is null. A null among
    /// the values is passed over.
    #[must_use]
    pub fn is_in<L: Into<Literal>>(self, values: impl IntoIterator<Item = L>) -> Self {
        let set = Set::of(values.into_iter().map(Into::into));
        call(Fun::IsIn(Arc::new(set)), [self])
    }

    /// Whether this is null.
    #[must_use]
    pub fn is_null(self) -> Self {
        call(Fun::IsNull, [self])
    }

    /// Whether this is not null.
    #[must_use]
    pub fn is_not_null(self) -> Self {
        !self.is_null()
    }

    /// This rounded at `decimals` places, half to even, on
    /// $x \cdot 10^\text{decimals}$. An integer is returned as it is. At most
    /// 22 places, up to which the power is exact.
    #[must_use]
    pub fn round(self, decimals: u32) -> Self {
        call(Fun::Round(decimals), [self])
    }

    /// This with values below `low` raised to it and values above `high`
    /// lowered to it. A null bound does not bind, and NaN is left.
    #[must_use]
    pub fn clip(self, low: impl Into<Self>, high: impl Into<Self>) -> Self {
        call(Fun::Clip, [self, low.into(), high.into()])
    }

    /// This as another kind, an error where a value does not convert. Text is
    /// a number only as a whole, without spaces; a float is an integer only
    /// when it is whole.
    #[must_use]
    pub fn cast(self, to: ColumnKind) -> Self {
        call(Fun::Cast { to, strict: true }, [self])
    }

    /// As [`cast`](Self::cast), null where a value does not convert.
    #[must_use]
    pub fn try_cast(self, to: ColumnKind) -> Self {
        call(Fun::Cast { to, strict: false }, [self])
    }

    /// The text without white space at its ends.
    #[must_use]
    pub fn trim(self) -> Self {
        call(Fun::Trim, [self])
    }

    /// The text in upper case, by Unicode's rules: `ß` becomes `SS`.
    #[must_use]
    pub fn upper(self) -> Self {
        call(Fun::Upper, [self])
    }

    /// The text, null where it is empty or nothing but white space.
    #[must_use]
    pub fn blank_as_null(self) -> Self {
        call(Fun::BlankAsNull, [self])
    }

    /// Whether the text holds `part`.
    #[must_use]
    pub fn contains(self, part: impl Into<String>) -> Self {
        call(Fun::Contains(part.into()), [self])
    }

    /// The year of a date, as an `i32`.
    #[must_use]
    pub fn year(self) -> Self {
        call(Fun::Year, [self])
    }

    /// The natural logarithm of a number, null where it is not positive, with
    /// the same bits on every CPU.
    #[must_use]
    pub fn ln(self) -> Self {
        call(Fun::Ln, [self])
    }

    /// One value of the rows of a group: the group of
    /// [`Frame::group_by`](crate::Frame::group_by) or of [`Expr::over`], and
    /// every row of the table elsewhere.
    #[must_use]
    pub fn agg(self, agg: Agg) -> Self {
        Self(Node::Agg(agg, Some(Box::new(self.0))))
    }

    /// This on the rows where `condition` is true, for [`Expr::agg`] to read;
    /// anywhere else it is an error.
    #[must_use]
    pub fn filter(self, condition: Self) -> Self {
        Self(Node::Filter(Box::new(self.0), Box::new(condition.0)))
    }

    /// This, an expression of aggregates, within the groups of the columns
    /// `by`, on every row of its group:
    /// `col("x") - col("x").agg(Agg::Mean).over(&["group"])`.
    #[must_use]
    pub fn over<S: AsRef<str>>(self, by: &[S]) -> Self {
        let by = by.iter().map(|name| name.as_ref().to_owned()).collect();
        Self(Node::Over(Box::new(self.0), by))
    }

    /// This under the name `name`.
    #[must_use]
    pub fn alias(self, name: impl Into<String>) -> Self {
        Self(Node::Alias(Box::new(self.0), name.into()))
    }

    /// The name of the column this makes: its alias, or the name of the first
    /// column it reads, `len` for [`len`] and `literal` for a constant.
    #[must_use]
    pub fn name(&self) -> &str {
        self.0.name()
    }

    /// The columns this reads, each once, in the order they are named.
    #[must_use]
    pub fn columns(&self) -> Vec<&str> {
        let mut names = Vec::new();
        self.0.visit(&mut |node| {
            let read: &[String] = match node {
                Node::Column(name) => std::slice::from_ref(name),
                Node::Over(_, by) => by,
                _ => &[],
            };
            for name in read {
                if !names.contains(&name.as_str()) {
                    names.push(name.as_str());
                }
            }
        });
        names
    }
}

impl Node {
    fn inputs(&self) -> Vec<&Self> {
        match self {
            Self::Column(_) | Self::Literal(_) | Self::Made(_) => Vec::new(),
            Self::Alias(input, _) | Self::Over(input, _) => vec![input],
            Self::Agg(_, input) => input.iter().map(AsRef::as_ref).collect(),
            Self::Filter(input, condition) => vec![input, condition],
            Self::Call(_, inputs) => inputs.iter().collect(),
        }
    }

    /// `see` of this and then of what it is made of, in order.
    fn visit<'n>(&'n self, see: &mut impl FnMut(&'n Self)) {
        // The groups of a window are named after what is worked out in them.
        if !matches!(self, Self::Over(..)) {
            see(self);
        }
        for input in self.inputs() {
            input.visit(see);
        }
        if matches!(self, Self::Over(..)) {
            see(self);
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Column(name) | Self::Alias(_, name) => name,
            Self::Literal(_) | Self::Made(_) => "literal",
            Self::Agg(_, None) => "len",
            // A choice is named after its values and not its condition.
            Self::Call(Fun::When, inputs) => inputs.get(1).map_or("literal", Self::name),
            _ => self
                .inputs()
                .first()
                .map_or("literal", |input| input.name()),
        }
    }
}

macro_rules! operators {
    ($($trait:ident :: $method:ident => $function:ident),*) => {$(
        impl<E: Into<Expr>> std::ops::$trait<E> for Expr {
            type Output = Self;

            fn $method(self, other: E) -> Self {
                call(Fun::$function, [self, other.into()])
            }
        }
    )*};
}

operators! { Add::add => Add, Sub::sub => Sub, Mul::mul => Mul, Div::div => Div }

impl std::ops::Not for Expr {
    type Output = Self;

    /// Whether this is false; null where it is null.
    fn not(self) -> Self {
        call(Fun::Not, [self])
    }
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
