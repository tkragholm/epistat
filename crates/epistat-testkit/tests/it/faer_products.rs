//! No library code of the workspace multiplies faer matrices with the `*`
//! operator.
//!
//! The operator runs on faer's global parallelism, every thread by default.
//! For the products the crates form, a few columns by many rows, the threads
//! spend most of their time waiting at a barrier, and a product inside a
//! rayon task competes with the pool. Library code calls
//! `epistat_linalg::matmul` with an explicit `Par`, or a product of
//! `epistat_linalg`, instead. Clippy's `disallowed-methods` cannot name an
//! operator, so this test reads the sources.
//!
//! It parses every `.rs` file under `crates/*/src` of the workspace, leaves
//! out items and modules under `#[cfg(test)]`, and reports a multiplication
//! whose operand is a reference (`&x`), a matrix view or transpose
//! (`.transpose()`, `.adjoint()`, `.as_ref()`, `.as_mat_ref()`, `.rb()`), or
//! a matrix made in place (`Mat::...`, `MatRef::...`, `Col::...`, `mat!`).
//! The types are not known here, so a product of two plain bindings
//! (`a * b` with both owned matrices) is not caught; the forms above are the
//! ones faer's products take in practice.
//!
//! The test needs the workspace's sources and passes without checking when
//! the crate is built outside it.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use syn::spanned::Spanned;
use syn::visit::Visit;

/// Methods that return a faer matrix view.
const VIEW_METHODS: [&str; 6] = [
    "transpose",
    "adjoint",
    "conjugate",
    "as_ref",
    "as_mat_ref",
    "rb",
];

/// Types whose associated functions make a faer matrix.
const MATRIX_TYPES: [&str; 5] = ["Mat", "MatRef", "MatMut", "Col", "Row"];

/// Whether an operand of `*` has one of the forms of a faer matrix.
fn is_matrix_like(expr: &syn::Expr) -> bool {
    match expr {
        syn::Expr::Reference(_) => true,
        syn::Expr::Paren(inner) => is_matrix_like(&inner.expr),
        syn::Expr::MethodCall(call) => VIEW_METHODS.contains(&call.method.to_string().as_str()),
        syn::Expr::Call(call) => match &*call.func {
            syn::Expr::Path(path) => {
                let segments: Vec<String> = path
                    .path
                    .segments
                    .iter()
                    .map(|s| s.ident.to_string())
                    .collect();
                segments.len() >= 2 && MATRIX_TYPES.contains(&segments[segments.len() - 2].as_str())
            }
            _ => false,
        },
        syn::Expr::Macro(mac) => mac.mac.path.is_ident("mat"),
        syn::Expr::Binary(binary) if matches!(binary.op, syn::BinOp::Mul(_)) => {
            is_matrix_like(&binary.left) || is_matrix_like(&binary.right)
        }
        _ => false,
    }
}

/// Whether the attributes hold `#[cfg(test)]`, alone or inside `all(..)`.
fn is_test_only(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        let Ok(list) = attr.meta.require_list() else {
            return false;
        };
        let tokens = list.tokens.to_string();
        let words: Vec<&str> = tokens
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .collect();
        attr.path().is_ident("cfg") && words.contains(&"test") && !words.contains(&"not")
    })
}

struct Finder<'a> {
    file: &'a Path,
    found: Vec<String>,
    /// Modules declared without a body under `#[cfg(test)]`, whose files are
    /// left out.
    test_modules: Vec<String>,
}

impl<'ast> Visit<'ast> for Finder<'_> {
    fn visit_item(&mut self, item: &'ast syn::Item) {
        let attrs = match item {
            syn::Item::Fn(f) => &f.attrs,
            syn::Item::Impl(i) => &i.attrs,
            syn::Item::Mod(m) => &m.attrs,
            syn::Item::Const(c) => &c.attrs,
            syn::Item::Static(s) => &s.attrs,
            syn::Item::Trait(t) => &t.attrs,
            _ => return syn::visit::visit_item(self, item),
        };
        if is_test_only(attrs) {
            if let syn::Item::Mod(m) = item
                && m.content.is_none()
            {
                self.test_modules.push(m.ident.to_string());
            }
            return;
        }
        syn::visit::visit_item(self, item);
    }

    fn visit_impl_item_fn(&mut self, f: &'ast syn::ImplItemFn) {
        if !is_test_only(&f.attrs) {
            syn::visit::visit_impl_item_fn(self, f);
        }
    }

    fn visit_expr_binary(&mut self, binary: &'ast syn::ExprBinary) {
        if matches!(binary.op, syn::BinOp::Mul(_) | syn::BinOp::MulAssign(_))
            && (is_matrix_like(&binary.left) || is_matrix_like(&binary.right))
        {
            let line = binary.span().start().line;
            self.found.push(format!("{}:{line}", self.file.display()));
        }
        syn::visit::visit_expr_binary(self, binary);
    }
}

/// The directory that holds the files of the modules `file` declares.
fn module_dir(file: &Path) -> PathBuf {
    let dir = file.parent().expect("a file in a directory");
    match file.file_stem().and_then(|s| s.to_str()) {
        Some("lib" | "main" | "mod") | None => dir.to_path_buf(),
        Some(stem) => dir.join(stem),
    }
}

/// Check `file` and the files of the modules it declares, except those
/// declared under `#[cfg(test)]`.
fn check_file(file: &Path, found: &mut Vec<String>) {
    let source = std::fs::read_to_string(file).expect("a readable source file");
    let parsed = syn::parse_file(&source)
        .unwrap_or_else(|error| panic!("{} does not parse: {error}", file.display()));
    let mut finder = Finder {
        file,
        found: Vec::new(),
        test_modules: Vec::new(),
    };
    finder.visit_file(&parsed);
    found.append(&mut finder.found);
    let dir = module_dir(file);
    for item in &parsed.items {
        let syn::Item::Mod(m) = item else { continue };
        if m.content.is_some() || finder.test_modules.contains(&m.ident.to_string()) {
            continue;
        }
        let name = m.ident.to_string();
        let flat = dir.join(format!("{name}.rs"));
        let nested = dir.join(&name).join("mod.rs");
        if flat.is_file() {
            check_file(&flat, found);
        } else if nested.is_file() {
            check_file(&nested, found);
        }
    }
}

#[test]
fn library_code_does_not_multiply_faer_matrices_with_the_operator() {
    let Ok(crates) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .canonicalize()
    else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(&crates) else {
        return;
    };
    let mut roots: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path().join("src").join("lib.rs"))
        .filter(|lib| lib.is_file())
        .collect();
    if roots.len() < 2 {
        return;
    }
    roots.sort();
    let mut found = Vec::new();
    for lib in &roots {
        check_file(lib, &mut found);
    }
    let mut message = String::new();
    let prefix = format!("{}/", crates.display());
    for place in &found {
        let _ = writeln!(message, "  {}", place.trim_start_matches(&prefix));
    }
    assert!(
        found.is_empty(),
        "faer's `*` operator in library code; use `epistat_linalg::matmul` with an explicit `Par`:\n{message}"
    );
}

#[test]
fn the_check_finds_the_forms_it_names() {
    let source = r"
        fn library(x: &Mat<f64>, y: MatRef<'_, f64>) {
            let a = x.transpose() * x;
            let b = &a * &a;
            let c = y * Mat::<f64>::identity(2, 2);
            let d = 2.0 * 3.0;
        }
        #[cfg(test)]
        mod tests {
            fn reference(x: &Mat<f64>) { let a = x.transpose() * x; }
        }
    ";
    let parsed = syn::parse_file(source).expect("parses");
    let mut finder = Finder {
        file: Path::new("example.rs"),
        found: Vec::new(),
        test_modules: Vec::new(),
    };
    finder.visit_file(&parsed);
    let lines: Vec<&str> = finder
        .found
        .iter()
        .map(|place| place.rsplit(':').next().expect("a line"))
        .collect();
    assert_eq!(lines, ["3", "4", "5"]);
}
