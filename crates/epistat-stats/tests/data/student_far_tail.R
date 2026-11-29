# Reference values for epistat_stats::dist::t far in the tail at small degrees
# of freedom, where t^2 overflows or nu / (nu + t^2) is below the smallest
# normal double: qt, pt and dt(log = TRUE), as f64 bit patterns.
# Run: PATH=/opt/homebrew/opt/r/bin:$PATH Rscript student_far_tail.R > student_far_tail.rs
bits <- function(x) {
  vapply(x, function(v) {
    h <- toupper(paste(rev(as.character(writeBin(v, raw(), endian = "little"))), collapse = ""))
    paste0("0x", paste(substring(h, c(1, 5, 9, 13), c(4, 8, 12, 16)), collapse = "_"))
  }, "")
}
cat(sprintf("// Generated with %s: qt, pt and dt far in the tail, as f64 bit patterns.\n\n",
            R.version.string))
# (p, nu, qt(p, nu)): quantiles from 1e154 to beyond the largest double.
cat("pub const QT_FAR: &[(u64, u64, u64)] = &[\n")
for (case in list(c(1e-10, 0.05), c(1e-20, 0.1), c(1e-5, 0.02), c(1e-80, 0.4),
                  c(1e-160, 1), c(1e-300, 2), c(1e-300, 0.05), c(1e-300, 0.3))) {
  p <- case[1]; nu <- case[2]
  cat(sprintf("    (%s, %s, %s),\n", bits(p), bits(nu), bits(qt(p, nu))))
}
cat("];\n\n")
# (z, nu, pt(z, nu), dt(z, nu, log = TRUE)) at z = -1e154 to -1e300.
cat("pub const PT_FAR: &[(u64, u64, u64, u64)] = &[\n")
for (nu in c(0.05, 0.3, 0.5, 1, 3)) {
  for (z in c(-2e154, -1e200, -1e300, -1.7e308)) {
    cat(sprintf("    (%s, %s, %s, %s),\n", bits(z), bits(nu), bits(pt(z, nu)),
                bits(dt(z, nu, log = TRUE))))
  }
}
cat("];\n")
