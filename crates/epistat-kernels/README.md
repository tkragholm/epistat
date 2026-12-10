# epistat-kernels

Vector kernels for the epistat crates: sums and dot products over eight
fixed lanes, searches for the first value that fails a test, sign-flip sums
for the multiplier bootstrap, the inner steps of a tiled Cholesky
factorisation, rank-one updates of a lower triangle over a run of rows, and
`exp`, `ln`, `ln_1p`, `exp_m1`, `log1p_exp`, `expit` and the sine and cosine
of an angle in turns over a slice.

Each kernel is compiled for every instruction set that `fearless_simd`
knows and runs the best one the CPU has, chosen at run time, so a plain
x86-64 build uses AVX2 where the CPU has it. A kernel fixes its lane width
in the source and does not fuse a multiply with an addition, so it gives the
same bits at every instruction set; its tests run it at each one this CPU
has and compare. The exponential and logarithm therefore give the same bits
on every platform, which the C library's do not.

```rust
let x = [0.5_f64, 1.5, -2.0, 4.0];
let y = [1.0_f64, 2.0, 3.0, 4.0];
assert_eq!(epistat_kernels::lanes::dot(&x, &y), 13.5);
assert_eq!(epistat_kernels::finite::first_non_finite(&[1.0, f64::NAN]), Some(1));
```

The crates use these kernels through their own functions, such as
`epistat_stats::sum::lanes`, so most code does not call this crate directly.
