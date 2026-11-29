# Helpers shared by the R scripts in this directory, which source it.

# The bit pattern of each double in x, as a Rust u64 literal such as
# 0x3FF0_0000_0000_0000.
bits <- function(x) {
  vapply(x, function(v) {
    h <- toupper(paste(rev(as.character(writeBin(v, raw(), endian = "little"))), collapse = ""))
    paste0("0x", paste(substring(h, c(1, 5, 9, 13), c(4, 8, 12, 16)), collapse = "_"))
  }, "")
}
