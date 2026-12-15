//! $x^y$, from a logarithm in double-double precision and the exponential
//! of `exp`.

use super::dd::{fast_two_sum, two_prod, two_sum};
use super::{
    Arith, EXP_HI, EXP_LO, LN2_HI, LN2_LO, Level, ROUND, Scalar, TWO_52, TWO_52_BITS, exp_q,
    exp_reduce, map2_into_body, reduce, scale, sum3,
};

/// $(-1)^{n+1}/n$ for $n$ from 3 to 12, the Taylor coefficients of
/// $\bigl(\log(1 + r) - r + r^2/2\bigr)/r^3$ in powers of $r$.
const LOG_COEFFICIENTS: [f64; 10] = [
    1.0 / 3.0,
    -1.0 / 4.0,
    1.0 / 5.0,
    -1.0 / 6.0,
    1.0 / 7.0,
    -1.0 / 8.0,
    1.0 / 9.0,
    -1.0 / 10.0,
    1.0 / 11.0,
    -1.0 / 12.0,
];

/// The index of [`LOG_INV`] for $i = 0$.
const LOG_ZERO: f64 = 37.0;

/// $c_i$, $1/(1 + i/128)$ rounded to a multiple of $2^{-10}$, for $i$ from
/// $-37$ to 53, so that $m c_i$ is within $2^{-7.4}$ of 1 for
/// $m \in [1 + (i - 1/2)/128, 1 + (i + 1/2)/128]$; [`LOG_HI`] and [`LOG_LO`]
/// hold $-\log c_i$ as double-doubles.
const LOG_INV: [f64; 91] = [
    1440.0 / 1024.0,
    1425.0 / 1024.0,
    1409.0 / 1024.0,
    1394.0 / 1024.0,
    1380.0 / 1024.0,
    1365.0 / 1024.0,
    1351.0 / 1024.0,
    1337.0 / 1024.0,
    1324.0 / 1024.0,
    1311.0 / 1024.0,
    1298.0 / 1024.0,
    1285.0 / 1024.0,
    1273.0 / 1024.0,
    1260.0 / 1024.0,
    1248.0 / 1024.0,
    1237.0 / 1024.0,
    1225.0 / 1024.0,
    1214.0 / 1024.0,
    1202.0 / 1024.0,
    1192.0 / 1024.0,
    1181.0 / 1024.0,
    1170.0 / 1024.0,
    1160.0 / 1024.0,
    1150.0 / 1024.0,
    1140.0 / 1024.0,
    1130.0 / 1024.0,
    1120.0 / 1024.0,
    1111.0 / 1024.0,
    1101.0 / 1024.0,
    1092.0 / 1024.0,
    1083.0 / 1024.0,
    1074.0 / 1024.0,
    1066.0 / 1024.0,
    1057.0 / 1024.0,
    1049.0 / 1024.0,
    1040.0 / 1024.0,
    1032.0 / 1024.0,
    1.0,
    1016.0 / 1024.0,
    1008.0 / 1024.0,
    1001.0 / 1024.0,
    993.0 / 1024.0,
    986.0 / 1024.0,
    978.0 / 1024.0,
    971.0 / 1024.0,
    964.0 / 1024.0,
    957.0 / 1024.0,
    950.0 / 1024.0,
    943.0 / 1024.0,
    936.0 / 1024.0,
    930.0 / 1024.0,
    923.0 / 1024.0,
    917.0 / 1024.0,
    910.0 / 1024.0,
    904.0 / 1024.0,
    898.0 / 1024.0,
    892.0 / 1024.0,
    886.0 / 1024.0,
    880.0 / 1024.0,
    874.0 / 1024.0,
    868.0 / 1024.0,
    862.0 / 1024.0,
    857.0 / 1024.0,
    851.0 / 1024.0,
    846.0 / 1024.0,
    840.0 / 1024.0,
    835.0 / 1024.0,
    830.0 / 1024.0,
    824.0 / 1024.0,
    819.0 / 1024.0,
    814.0 / 1024.0,
    809.0 / 1024.0,
    804.0 / 1024.0,
    799.0 / 1024.0,
    794.0 / 1024.0,
    790.0 / 1024.0,
    785.0 / 1024.0,
    780.0 / 1024.0,
    776.0 / 1024.0,
    771.0 / 1024.0,
    767.0 / 1024.0,
    762.0 / 1024.0,
    758.0 / 1024.0,
    753.0 / 1024.0,
    749.0 / 1024.0,
    745.0 / 1024.0,
    741.0 / 1024.0,
    736.0 / 1024.0,
    732.0 / 1024.0,
    728.0 / 1024.0,
    724.0 / 1024.0,
];

/// The leading part of $-\log c_i$, for the entries of [`LOG_INV`].
const LOG_HI: [f64; 91] = [
    f64::from_bits(0xbfd5_d1bd_bf58_09ca),
    f64::from_bits(0xbfd5_262d_eeb9_8879),
    f64::from_bits(0xbfd4_6d2d_9c28_0567),
    f64::from_bits(0xbfd3_bdd2_4eb1_4b6a),
    f64::from_bits(0xbfd3_1871_c954_4185),
    f64::from_bits(0xbfd2_6561_f133_862d),
    f64::from_bits(0xbfd1_bc79_4fd1_c8cc),
    f64::from_bits(0xbfd1_11ce_4003_ee4d),
    f64::from_bits(0xbfd0_71b8_5fcd_590d),
    f64::from_bits(0xbfcf_a01c_3bb5_7cbc),
    f64::from_bits(0xbfce_598e_d5a8_7e2f),
    f64::from_bits(0xbfcd_0fb7_f225_5e51),
    f64::from_bits(0xbfcb_dc46_ae34_4b13),
    f64::from_bits(0xbfca_8bec_fc88_2f19),
    f64::from_bits(0xbfc9_525a_9cf4_56b4),
    f64::from_bits(0xbfc8_3040_c91b_cf2e),
    f64::from_bits(0xbfc6_f0d2_8ae5_6b4c),
    f64::from_bits(0xbfc5_c940_0759_72b9),
    f64::from_bits(0xbfc4_83bc_cce6_e3dd),
    f64::from_bits(0xbfc3_71fc_201e_8f74),
    f64::from_bits(0xbfc2_4231_13ba_50e3),
    f64::from_bits(0xbfc1_0f8e_4225_39b1),
    f64::from_bits(0xbfbf_ec91_31db_eabb),
    f64::from_bits(0xbfbd_b527_0187_d927),
    f64::from_bits(0xbfbb_78c8_2bb0_eda1),
    f64::from_bits(0xbfb9_375e_5559_5ede),
    f64::from_bits(0xbfb6_f0d2_8ae5_6b4c),
    f64::from_bits(0xbfb4_e011_08a3_5ae6),
    f64::from_bits(0xbfb2_8f83_450e_da8d),
    f64::from_bits(0xbfb0_7598_3598_e471),
    f64::from_bits(0xbfac_ae72_fb95_c20b),
    f64::from_bits(0xbfa8_68a8_3083_f6cf),
    f64::from_bits(0xbfa4_94ac_c34d_911c),
    f64::from_bits(0xbfa0_3d5d_85e7_3eef),
    f64::from_bits(0xbf98_b31f_aca9_b00e),
    f64::from_bits(0xbf8f_c0a8_b0fc_03e4),
    f64::from_bits(0xbf7f_e02a_6b10_6789),
    0.0,
    f64::from_bits(0x3f80_1015_7588_de71),
    f64::from_bits(0x3f90_2056_5893_5847),
    f64::from_bits(0x3f97_4321_d3d0_06d3),
    f64::from_bits(0x3f9f_7a9b_1678_2856),
    f64::from_bits(0x3fa3_5c8b_faa1_306b),
    f64::from_bits(0x3fa7_8859_5a35_77ba),
    f64::from_bits(0x3fab_35dd_9b58_baad),
    f64::from_bits(0x3fae_ea31_c006_b87c),
    f64::from_bits(0x3fb1_52b7_99bb_3cc9),
    f64::from_bits(0x3fb3_33d7_f818_3f4b),
    f64::from_bits(0x3fb5_1887_4226_130a),
    f64::from_bits(0x3fb7_00d3_0aea_c0e1),
    f64::from_bits(0x3fb8_a647_7a91_dc29),
    f64::from_bits(0x3fba_956d_3eca_de63),
    f64::from_bits(0x3fbc_40d6_425a_5cb1),
    f64::from_bits(0x3fbe_3707_ee30_487b),
    f64::from_bits(0x3fbf_e891_39db_d566),
    f64::from_bits(0x3fc0_ce7e_cdcc_c28d),
    f64::from_bits(0x3fc1_aa2b_7e23_f72a),
    f64::from_bits(0x3fc2_8753_bc11_aba5),
    f64::from_bits(0x3fc3_65fc_b015_9016),
    f64::from_bits(0x3fc4_462b_9dc9_b3dc),
    f64::from_bits(0x3fc5_27e5_e4a1_b58d),
    f64::from_bits(0x3fc6_0b31_00b0_9476),
    f64::from_bits(0x3fc6_c9d0_7d20_3fc7),
    f64::from_bits(0x3fc7_b009_1651_528c),
    f64::from_bits(0x3fc8_7121_3750_e994),
    f64::from_bits(0x3fc9_5a5a_dcf7_017f),
    f64::from_bits(0x3fca_1dfc_40f1_b7f1),
    f64::from_bits(0x3fca_e2ca_6f67_2bd4),
    f64::from_bits(0x3fcb_d087_383b_d8ad),
    f64::from_bits(0x3fcc_97f8_079d_44ec),
    f64::from_bits(0x3fcd_60a1_7f90_3515),
    f64::from_bits(0x3fce_2a87_7a6b_2c12),
    f64::from_bits(0x3fce_f5ad_e4dc_ffe6),
    f64::from_bits(0x3fcf_c218_be62_0a5e),
    f64::from_bits(0x3fd0_47e6_0cde_83b8),
    f64::from_bits(0x3fd0_9aa5_72e6_c6d4),
    f64::from_bits(0x3fd1_02ac_0a35_cc1c),
    f64::from_bits(0x3fd1_6b5c_cbac_fb73),
    f64::from_bits(0x3fd1_bf99_635a_6b95),
    f64::from_bits(0x3fd2_2981_fbef_797b),
    f64::from_bits(0x3fd2_7eba_f58d_8c9d),
    f64::from_bits(0x3fd2_e9e2_bce1_2286),
    f64::from_bits(0x3fd3_401e_12ae_cba1),
    f64::from_bits(0x3fd3_ac8c_a38e_5c5f),
    f64::from_bits(0x3fd4_03d0_86ce_a79c),
    f64::from_bits(0x3fd4_5b8c_0a17_df13),
    f64::from_bits(0x3fd4_b3c0_7726_7e9a),
    f64::from_bits(0x3fd5_22ae_0738_a3d8),
    f64::from_bits(0x3fd5_7bf7_53c8_d1fb),
    f64::from_bits(0x3fd5_d5bd_df59_5f30),
    f64::from_bits(0x3fd6_3003_0b3a_ac49),
];

/// The rest of $-\log c_i$ beyond [`LOG_HI`].
const LOG_LO: [f64; 91] = [
    f64::from_bits(0xbc74_2363_83dc_7fe1),
    f64::from_bits(0xbc58_23dd_ad7f_cfa1),
    f64::from_bits(0x3c6b_1413_0114_bd36),
    f64::from_bits(0xbc52_da3c_6449_a7d0),
    f64::from_bits(0x3c35_1acc_4c09_b379),
    f64::from_bits(0xbc61_0cdf_548b_d15c),
    f64::from_bits(0xbc6e_7170_8b08_3dbd),
    f64::from_bits(0x3c61_b84b_5a5b_5b2a),
    f64::from_bits(0xbc5d_1707_f97b_de80),
    f64::from_bits(0xbc41_c0a3_c50f_47ad),
    f64::from_bits(0x3c5a_5e78_f4c5_0659),
    f64::from_bits(0x3c64_ac81_8cec_a4c4),
    f64::from_bits(0x3c52_ff70_a6be_a623),
    f64::from_bits(0x3c5e_8c37_918c_39eb),
    f64::from_bits(0xbc6d_904c_1d4e_2e26),
    f64::from_bits(0x3c61_c723_3219_bcc5),
    f64::from_bits(0x3c69_06d9_9184_b992),
    f64::from_bits(0xbc5a_dccb_7337_9cc5),
    f64::from_bits(0xbc62_9391_fb1b_4b22),
    f64::from_bits(0xbc5d_e6cb_62af_18a0),
    f64::from_bits(0x3bde_3ba7_66fc_9a72),
    f64::from_bits(0xbc58_f798_d39f_1b7d),
    f64::from_bits(0x3c55_746b_9981_b36c),
    f64::from_bits(0xbc5e_15ab_8607_d2ac),
    f64::from_bits(0xbc20_878c_f032_7e21),
    f64::from_bits(0x3c4e_463f_9e4d_d920),
    f64::from_bits(0x3c59_06d9_9184_b992),
    f64::from_bits(0x3c48_1069_d28d_b75b),
    f64::from_bits(0xbc5d_6a84_65da_24a3),
    f64::from_bits(0xbc48_0da5_333c_45b8),
    f64::from_bits(0x3c4f_9012_d8df_3f0e),
    f64::from_bits(0x3c2d_09a5_6349_43db),
    f64::from_bits(0xbc4e_295b_f491_ccc5),
    f64::from_bits(0xbc22_c1da_539d_60ed),
    f64::from_bits(0xbc1d_5a46_da6f_6772),
    f64::from_bits(0x3c18_3092_c596_42a1),
    f64::from_bits(0x3bce_44b7_e371_1ebf),
    0.0,
    f64::from_bits(0x3c14_6662_d417_ced0),
    f64::from_bits(0x3c32_7c8e_8416_e71f),
    f64::from_bits(0xbc39_6f01_6b88_7bf4),
    f64::from_bits(0xbc33_6c72_0c14_7756),
    f64::from_bits(0xbc05_0830_a655_43a4),
    f64::from_bits(0x3c4e_5ef8_98b6_7923),
    f64::from_bits(0xbc26_5261_54e3_79df),
    f64::from_bits(0xbc43_e4fc_93b7_b66c),
    f64::from_bits(0xbc59_4838_1841_487f),
    f64::from_bits(0x3c5a_92af_c8ef_70b1),
    f64::from_bits(0x3c3d_9625_8b3d_8a8f),
    f64::from_bits(0xbc27_2566_212c_dd05),
    f64::from_bits(0xbc4f_a832_1490_4842),
    f64::from_bits(0x3c5e_5300_b12b_d55e),
    f64::from_bits(0x3c32_1d19_30dc_8acd),
    f64::from_bits(0x3c50_9cce_cd57_9d99),
    f64::from_bits(0xbc5a_c9f4_215f_9393),
    f64::from_bits(0xbc66_92a0_055d_c959),
    f64::from_bits(0xbc4c_6ef1_d9b2_ef7e),
    f64::from_bits(0xbc66_394d_9fa3_3311),
    f64::from_bits(0x3c57_d411_a5b9_44ad),
    f64::from_bits(0xbc56_29c4_6c18_6385),
    f64::from_bits(0xbc27_1a96_8239_5bfd),
    f64::from_bits(0xbc55_b262_3e05_016b),
    f64::from_bits(0x3c48_0a04_c9a4_6c61),
    f64::from_bits(0x3c64_069f_3035_18c8),
    f64::from_bits(0x3c6d_685f_35ee_a2a0),
    f64::from_bits(0x3c51_42c5_07fb_7a3d),
    f64::from_bits(0xbc2e_009e_6f01_8fe8),
    f64::from_bits(0x3c6a_b5ca_9eaa_088a),
    f64::from_bits(0x3c3d_d355_f6a5_16d7),
    f64::from_bits(0x3c66_1a8c_6e6c_4ee7),
    f64::from_bits(0xbc6c_0df8_41a7_1b7a),
    f64::from_bits(0xbc5f_a21e_3df9_9430),
    f64::from_bits(0xbc50_8ab2_ddc7_08a0),
    f64::from_bits(0xbc56_e438_c258_187f),
    f64::from_bits(0xbc70_7796_3406_1cbc),
    f64::from_bits(0x3c64_3c2e_6868_4d53),
    f64::from_bits(0x3c40_8808_0a5e_68b4),
    f64::from_bits(0x3c76_6fbd_28b4_0935),
    f64::from_bits(0xbc61_2aeb_8424_9223),
    f64::from_bits(0xbc40_b04a_c06c_ebe0),
    f64::from_bits(0xbc68_800b_4bda_6c97),
    f64::from_bits(0x3c18_251a_3b83_d97a),
    f64::from_bits(0xbc5c_d55b_8a47_46c0),
    f64::from_bits(0xbc7f_7de0_15f2_53ee),
    f64::from_bits(0xbc70_a8bb_78cf_7cda),
    f64::from_bits(0x3c7d_be30_5eaf_5a20),
    f64::from_bits(0x3c72_e5fb_eb51_8508),
    f64::from_bits(0xbc68_f7e9_b38a_6979),
    f64::from_bits(0xbc60_908d_15f8_8b63),
    f64::from_bits(0xbc76_5411_48cb_b8a2),
    f64::from_bits(0x3c6d_c18c_e51f_ff99),
];

/// $\log x$ for a positive finite $x$ as a double-double $h + l$, to within
/// about $2^{-70}$ of $\lvert \log x \rvert$ (and of $2^{-8}$ where that is
/// smaller), the precision that `pow` needs: an error $\delta$ here moves
/// $x^y$ by the factor $e^{y \delta}$.
///
/// With $x = 2^k m$, $m \in [\sqrt{2}/2, \sqrt{2})$ as in `ln` (a subnormal
/// $x$ scaled by $2^{54}$ first), $i = \operatorname{round}(128 (m - 1))$
/// and $c_i$ from [`LOG_INV`],
///
/// $$
/// \log x = k \log 2 - \log c_i + \log(1 + r), \qquad r = m c_i - 1,
/// \qquad \lvert r \rvert \le 2^{-7.4},
/// $$
///
/// as in Tang's table-driven logarithm. $r = r_h + r_l$ comes from
/// [`two_prod`], $r_h^2/2$ exactly from another, and
///
/// $$
/// \log(1 + r) \approx r_h - \frac{r_h^2}{2} + r_l (1 - r_h) + r_h^3 P(r_h),
/// \qquad P(r) = \frac{1}{3} - \frac{r}{4} + \dots - \frac{r^9}{12},
/// $$
///
/// whose next term is below $2^{-80}$ relative to $r$. The terms are added
/// largest first, $k L_{\text{hi}}$, $-\log c_i$, $r_h$ and $-r_h^2/2$ by
/// [`two_sum`] and the rest as one small sum.
// An unoptimised build keeps every temporary of an inlined function in its own
// stack slot, and `pow` inlined whole needs more than the 2 MB of a test or
// rayon thread. There the two halves are calls; optimised builds inline them.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn ln_parts<A: Arith>(a: A, x: A::F) -> (A::F, A::F) {
    let subnormal = a.lt(x, a.f(f64::MIN_POSITIVE));
    let u = a.select(subnormal, x * a.f(18_014_398_509_481_984.0), x);
    let (k, f) = reduce(a, u);
    let k = k - a.select(subnormal, a.f(54.0), a.f(0.0));
    let i = (f * a.f(128.0) + a.f(ROUND)) - a.f(ROUND) + a.f(LOG_ZERO);
    let (p, pe) = two_prod(a, f + a.f(1.0), a.lookup(i, &LOG_INV));
    let (rh, rl) = fast_two_sum(a, p - a.f(1.0), pe);
    let (h, he) = two_prod(a, rh, rh);
    let (h, he) = (h * a.f(0.5), he * a.f(0.5));
    let c = |j: usize| a.f(LOG_COEFFICIENTS[j]);
    let pair = |j: usize| c(j) + c(j + 1) * rh;
    let r2 = rh * rh;
    let r4 = r2 * r2;
    let poly = ((pair(0) + pair(2) * r2) + (pair(4) + pair(6) * r2) * r4) + pair(8) * (r4 * r4);
    let tail = (rh * r2) * poly;
    let (s, e1) = two_sum(a, k * a.f(LN2_HI), a.lookup(i, &LOG_HI));
    let (s, e2) = two_sum(a, s, rh);
    let (s, e3) = two_sum(a, s, -h);
    let small = (k * a.f(LN2_LO) + a.lookup(i, &LOG_LO)) + ((rl - he) + (tail - rl * rh));
    fast_two_sum(a, s, ((e1 + e2) + e3) + small)
}

/// $2^{66}$: $y$ is clamped to $\pm 2^{66}$, beyond which $\lvert y \log x \rvert$
/// exceeds $2^{12}$ for every $x \ne 1$ (where $\lvert \log x \rvert \ge 2^{-54}$),
/// so that $x^y$ is 0 or infinite either way.
const Y_CAP: f64 = 73_786_976_294_838_206_464.0;

/// $2^{53}$, from which every `f64` is an even integer.
const TWO_53: f64 = 9_007_199_254_740_992.0;

/// $e^{z_h + z_l}$ for a double-double $z$: `exp`, with the reduced
/// argument $r$ of $z_h$ and $z_l$ added by [`two_sum`] into a new $r$ and
/// rounding error $c$. $z_l$ is up to $2^{-44}$, too large for the
/// first-order term $c (1 + r)$ of `exp`, so it goes into $r$ itself; it is
/// dropped where $z_h$ is clamped.
// As for `ln_parts`.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn exp_dd<A: Arith>(a: A, zh: A::F, zl: A::F) -> A::F {
    let inside = a.and(a.ge(zh, a.f(EXP_LO)), a.gt(a.f(EXP_HI), zh));
    let (k, r, c) = exp_reduce(a, zh, EXP_LO, EXP_HI);
    let (r, e) = two_sum(a, r, a.select(inside, zl, a.f(0.0)));
    let q = exp_q(a, r, c + e);
    scale(a, sum3::<A>(a.f(1.0), r, q), k)
}

/// $1.0$ where the sign bit of `x` is set, else $0.0$.
#[inline(always)]
fn sign_bit<A: Arith>(a: A, x: A::F) -> A::F {
    a.float(a.or_u(a.shr(a.bits(x), 63), TWO_52_BITS)) - a.f(TWO_52)
}

/// $x^y = e^{y \log \lvert x \rvert}$ with the sign and special values of the
/// C library's `pow`. $\log \lvert x \rvert = h + l$ comes from
/// [`ln_parts`] to about $2^{-70}$, $y (h + l) = z_h + z_l$ by [`two_prod`],
/// and $e^{z_h + z_l}$ from [`exp_dd`]: an error $\delta$ in $z$ moves the
/// result by the factor $e^{\delta}$, and with $\lvert z \rvert \le 746$ the
/// $2^{-70}$ costs at most $2^{-60}$ of it.
///
/// $y$ is an integer where it equals $\operatorname{round}(y)$, formed by
/// adding and subtracting $2^{52}$, and odd where the last bit of that sum
/// is set and $\lvert y \rvert \lt 2^{53}$.
#[inline(always)]
fn pow_core<A: Arith>(a: A, x: A::F, y: A::F) -> A::F {
    let (zero, one, inf) = (a.f(0.0), a.f(1.0), a.f(f64::INFINITY));
    let ax = a.abs(x);
    let ay = a.abs(y);
    let (h, l) = ln_parts(a, ax);
    let yc = a.select(a.gt(y, a.f(Y_CAP)), a.f(Y_CAP), y);
    let yc = a.select(a.lt(yc, a.f(-Y_CAP)), a.f(-Y_CAP), yc);
    let (zh, ze) = two_prod(a, yc, h);
    let (zh, zl) = fast_two_sum(a, zh, ze + yc * l);
    let v = exp_dd(a, zh, zl);
    // Whether y is an integer, and odd.
    let two52 = a.f(TWO_52);
    let below = a.lt(ay, two52);
    let integer = a.eq(a.select(below, (ay + two52) - two52, ay), ay);
    let last = a.select(below, ay + two52, ay);
    let parity = a.float(a.or_u(a.and_u(a.bits(last), 1), TWO_52_BITS)) - two52;
    let odd = a.and(a.and(integer, a.lt(ay, a.f(TWO_53))), a.eq(parity, one));
    let negative = a.eq(sign_bit(a, x), one);
    let positive_y = a.gt(y, zero);
    // Zero and infinite x, the sign, and a negative x with a fractional y.
    let v = a.select(a.eq(ax, zero), a.select(positive_y, zero, inf), v);
    let v = a.select(a.eq(ax, inf), a.select(positive_y, inf, zero), v);
    let v = a.select(a.and(negative, odd), -v, v);
    let finite = a.and(a.gt(ax, zero), a.lt(ax, inf));
    let v = a.select(
        a.and(a.and(negative, finite), a.not(integer)),
        a.f(f64::NAN),
        v,
    );
    // An infinite y.
    let grows = a.or(
        a.and(a.gt(ax, one), positive_y),
        a.and(a.lt(ax, one), a.lt(y, zero)),
    );
    let limit = a.select(a.eq(ax, one), one, a.select(grows, inf, zero));
    let v = a.select(a.eq(ay, inf), limit, v);
    // NaN, then the two cases that are 1 even for a NaN.
    let nan = a.not(a.and(a.eq(x, x), a.eq(y, y)));
    let v = a.select(nan, a.f(f64::NAN), v);
    let v = a.select(a.eq(x, one), one, v);
    a.select(a.eq(y, zero), one, v)
}

function2!(
    pow_core,
    /// $x^y$, with the special values of the C library's `pow`: 1 for
    /// $y = \pm 0$ and for $x = 1$, even with a NaN; NaN for a negative finite
    /// $x$ and a $y$ that is not an integer; the sign of $x$ kept for an odd
    /// integer $y$; and the limits at zeros and infinities.
    pow,
    pow_into,
    pow_into_at
);
