//! The relative survival specifications on a table against R: [`RsSurv`]
//! with Ederer II against `relsurv::rs.surv`, [`Survexp`] with Ederer I and
//! the conditional method against `survival::survexp`, and [`CmpRel`]
//! against `relsurv::cmp.rel`, each by stratum.
//!
//! The rate table is small and written here: 11 age cells of ten years, two
//! sexes and 9 calendar cells of five years, all in days, with the hazard
//! per day $\exp(-10.5 + 0.9 a + 0.35\,\text{male} - 0.06 y) / 365$ in age cell
//! $a$ and calendar cell $y$, whose first and last cells reach without limit
//! as in R. The 40 patients and the R values are written out by the script
//! below, run with R 4.6.2, survival 3.8-13 and relsurv 2.3-3. Deaths fall on
//! whole days and censorings on half days, and `rs.surv` steps by half a day,
//! so its Ederer II and `cmp.rel`'s integrals are exact on these data, and
//! `survexp`'s conditional curve is asked at every exit time. The values are
//! therefore checked to the rounding of sums over a few thousand steps,
//! `1e-11` relative.
//!
//! ```r
//! library(survival); library(relsurv)
//! set.seed(20261210)
//! day0 <- as.numeric(as.Date("1980-01-01"))
//! age_cuts <- (0:10) * 3650
//! year_cuts <- day0 + (0:8) * 5 * 365
//! haz <- array(0, dim = c(11, 2, 9))
//! for (a in 1:11) for (s in 1:2) for (y in 1:9)
//!   haz[a, s, y] <- exp(-10.5 + 0.9 * (a - 1) + 0.35 * (s == 1) - 0.06 * (y - 1)) / 365
//! rt <- haz
//! attributes(rt) <- list(dim = c(11L, 2L, 9L),
//!   dimnames = list(as.character(0:10), c("male", "female"), as.character(0:8)),
//!   dimid = c("age", "sex", "year"), type = c(2L, 1L, 3L),
//!   cutpoints = list(age_cuts, NULL, as.Date(year_cuts, origin = "1970-01-01")),
//!   class = "ratetable")
//! n <- 40
//! d <- data.frame(age0 = floor(runif(n, 40, 85) * 365),
//!                 date0 = floor(runif(n, day0 + 5 * 365, day0 + 25 * 365)),
//!                 sex = sample(1:2, n, TRUE), grp = sample(1:2, n, TRUE))
//! rate <- c(1 / 1500, 1 / 2500)[d$grp]
//! tt <- 1 + floor(-log(runif(n)) / rate)
//! cc <- 100.5 + floor(runif(n, 0, 3000))
//! d$time <- pmin(tt, cc); d$status <- as.numeric(tt <= cc)
//! d$dt <- as.Date(d$date0, origin = "1970-01-01")
//! rmap <- list(age = age0, sex = sex, year = dt)
//! rs.surv(Surv(time, status) ~ grp, data = d, ratetable = rt, rmap = rmap,
//!         method = "ederer2", type = "fleming-harrington",
//!         conf.type = "log-log", precision = 0.5)
//! asked <- c(0, 100.5, 365, 730.25, 1500, 2500)
//! survexp(~ grp, data = d, ratetable = rt, rmap = rmap, times = asked,
//!         method = "ederer")
//! survexp(time ~ grp, data = d, ratetable = rt, rmap = rmap,
//!         times = sort(unique(c(asked, d$time))), method = "conditional")
//! cmp.rel(Surv(time, status) ~ grp, data = d, ratetable = rt, rmap = rmap)
//! ```
//!
//! The `rmap` of each call is written with `rmap = list(age = age0, sex =
//! sex, year = dt)` in full in R.

#![expect(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    reason = "the values are R's, printed with 17 significant digits"
)]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "statuses, groups, sexes and counts are small whole numbers written by R as doubles, and times are copied from R and compared exactly"
)]

use epistat_core::{Per, Table, TimeUnit};
use epistat_kernels::math;
use epistat_survival::ratetable::RateTable;
use epistat_survival::relsurv::{NetMethod, SurvexpMethod};
use epistat_survival::{CmpRel, RsSurv, Surv, Survexp};

/// 1 January 1980 in days since 1970.
const DAY0: f64 = 3652.0;
const TOLERANCE: f64 = 1e-11;

const AGE0: [f64; 40] = [
    29886.0, 18466.0, 30586.0, 15645.0, 28651.0, 25742.0, 27544.0, 20111.0, 29050.0, 27008.0,
    20075.0, 28862.0, 18621.0, 19687.0, 19083.0, 14911.0, 27646.0, 17924.0, 24578.0, 27579.0,
    25604.0, 15556.0, 17011.0, 17848.0, 23774.0, 16159.0, 17101.0, 28645.0, 30008.0, 28497.0,
    21396.0, 28367.0, 23245.0, 25551.0, 23400.0, 28182.0, 20575.0, 22578.0, 29059.0, 29193.0,
];
const DATE0: [f64; 40] = [
    5870.0, 9251.0, 10799.0, 11210.0, 6655.0, 9468.0, 9783.0, 7452.0, 7202.0, 10634.0, 8498.0,
    10076.0, 7617.0, 12370.0, 9584.0, 9962.0, 10016.0, 11379.0, 8436.0, 5571.0, 8020.0, 11793.0,
    8947.0, 8547.0, 10420.0, 11419.0, 5813.0, 6411.0, 11569.0, 6863.0, 11015.0, 8638.0, 10018.0,
    8524.0, 8404.0, 11415.0, 10611.0, 12382.0, 10405.0, 8464.0,
];
const SEX: [f64; 40] = [
    2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0,
    2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 1.0,
    1.0, 1.0,
];
const GRP: [f64; 40] = [
    2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 2.0,
    1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 2.0,
    1.0, 2.0,
];
const TIME: [f64; 40] = [
    1536.5, 828.0, 383.5, 766.5, 1886.0, 2466.0, 1852.5, 1155.5, 881.0, 2003.0, 782.0, 540.5,
    932.5, 38.0, 313.5, 1318.0, 374.0, 74.0, 821.0, 474.0, 297.5, 699.5, 1377.5, 1267.5, 1757.5,
    838.0, 448.5, 174.5, 111.5, 721.5, 1413.5, 1085.5, 2972.5, 1624.0, 1097.5, 99.0, 82.0, 863.0,
    2578.5, 2892.5,
];
const STATUS: [f64; 40] = [
    0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0,
    0.0, 0.0,
];
// rs.surv ederer2 grp=1
const RS_TIME_1: [f64; 24] = [
    38.0, 82.0, 99.0, 111.5, 174.5, 297.5, 383.5, 474.0, 540.5, 699.5, 721.5, 766.5, 838.0, 881.0,
    932.5, 1155.5, 1318.0, 1377.5, 1413.5, 1757.5, 1886.0, 2003.0, 2466.0, 2578.5,
];
const RS_N_RISK_1: [f64; 24] = [
    24.0, 23.0, 22.0, 21.0, 20.0, 19.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0,
    8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
];
const RS_SURV_1: [f64; 24] = [
    0.96027479783190239,
    0.92066211271926379,
    0.88022734843407813,
    0.88056912300480561,
    0.88234032630612524,
    0.88611276194531208,
    0.8889057417568631,
    0.84085732185444295,
    0.84287696693240799,
    0.8476101442341748,
    0.84836912189335356,
    0.84980461221580572,
    0.78412216469518503,
    0.717333495181535,
    0.71864637586166757,
    0.72488662024884898,
    0.64420255452849318,
    0.64608935487455288,
    0.64740250585226145,
    0.66173023384942942,
    0.520423948859291,
    0.37548945732960731,
    0.23545417441001418,
    0.23828495811924191,
];
const RS_SE_1: [f64; 24] = [
    0.041666666666666664,
    0.060220181661574855,
    0.07544922784119408,
    0.07544922784119408,
    0.07544922784119408,
    0.07544922784119408,
    0.07544922784119408,
    0.09567023358542176,
    0.09567023358542176,
    0.09567023358542176,
    0.09567023358542176,
    0.09567023358542176,
    0.12687489128560311,
    0.15608235277779151,
    0.15608235277779151,
    0.15608235277779151,
    0.19996674935761435,
    0.19996674935761435,
    0.19996674935761435,
    0.19996674935761435,
    0.3201354414129291,
    0.46216643318155642,
    0.68088017445051374,
    0.68088017445051374,
];
const RS_LOWER_1: [f64; 24] = [
    0.7379054679697572,
    0.70844749106911842,
    0.66590555994969647,
    0.66577276109076411,
    0.66503034718741516,
    0.66312552246910328,
    0.66140322985176703,
    0.59970019298709987,
    0.59931816328221776,
    0.59813719365324391,
    0.59790819805464845,
    0.59744336961894273,
    0.50858403298325672,
    0.43416890374049427,
    0.43432207646427701,
    0.4349144190757559,
    0.34225930347559258,
    0.34251827158322268,
    0.34269040189651168,
    0.3441103085513384,
    0.1814184880959438,
    0.084614439362628843,
    0.026278980319545148,
    0.026337288500914394,
];
const RS_UPPER_1: [f64; 24] = [
    0.99460841316113069,
    0.98037088243184534,
    0.96076321633043704,
    0.96101567703160773,
    0.96231575173397021,
    0.96503720496631007,
    0.96700868915337046,
    0.94293498947822452,
    0.94452644050116397,
    0.94820116179094893,
    0.94878304524868939,
    0.94987787665876211,
    0.91624506288631369,
    0.87609318144235715,
    0.87731781602214431,
    0.88308971289478488,
    0.83497462000051514,
    0.83686828957789983,
    0.8381823221160003,
    0.85230571477624073,
    0.77888408022412947,
    0.67807052050390526,
    0.56283009131815809,
    0.5679840490317839,
];
// rs.surv ederer2 grp=2
const RS_TIME_2: [f64; 16] = [
    74.0, 313.5, 374.0, 448.5, 782.0, 821.0, 828.0, 863.0, 1085.5, 1097.5, 1267.5, 1536.5, 1624.0,
    1852.5, 2892.5, 2972.5,
];
const RS_N_RISK_2: [f64; 16] = [
    16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
];
const RS_SURV_2: [f64; 16] = [
    0.94155913456205276,
    0.94906714300805717,
    0.885511836407324,
    0.88776315346052015,
    0.82668242294501415,
    0.75596777930492498,
    0.68421933403138724,
    0.61334485417914686,
    0.62097610597885955,
    0.6213217056100333,
    0.62668942099733449,
    0.63663137917304824,
    0.49797800762995037,
    0.50584523648007429,
    0.54426888392483574,
    0.54559571088696412,
];
const RS_SE_2: [f64; 16] = [
    0.0625,
    0.0625,
    0.094912016185130788,
    0.094912016185130788,
    0.12630413794001752,
    0.15561875873649786,
    0.18497891250271833,
    0.21578433002197822,
    0.21578433002197822,
    0.21578433002197822,
    0.21578433002197822,
    0.21578433002197822,
    0.33024669125221223,
    0.33024669125221223,
    0.33024669125221223,
    0.33024669125221223,
];
const RS_LOWER_2: [f64; 16] = [
    0.63099876158571644,
    0.58014288960345861,
    0.57036093849545366,
    0.5666601157689285,
    0.49717065543239775,
    0.43505257573798828,
    0.37286852903635509,
    0.3131130249338232,
    0.31426498693765226,
    0.31431252209668109,
    0.31499715634763248,
    0.31598573008540787,
    0.17132169527989932,
    0.17174099719563735,
    0.17154123723570089,
    0.1714609737461314,
];
const RS_UPPER_2: [f64; 16] = [
    0.99215556491361157,
    0.99499356910799042,
    0.97401348720486147,
    0.97535613467222149,
    0.94948028698908526,
    0.91025147855403588,
    0.86418458499011375,
    0.81401013876275696,
    0.82191068461480954,
    0.8222659976798552,
    0.82775641637140318,
    0.83778257113984045,
    0.7591724289258488,
    0.7682486610130741,
    0.81066346668595901,
    0.81206893364056543,
];
// survexp ederer
const ASKED: [f64; 6] = [0.0, 100.5, 365.0, 730.25, 1500.0, 2500.0];
const EDERER_1: [f64; 6] = [
    1.0,
    0.99701684544224534,
    0.98793717229341083,
    0.97324404882501325,
    0.93922373536454307,
    0.89413546458667459,
];
const EDERER_N_1: [f64; 6] = [24.0, 24.0, 24.0, 24.0, 24.0, 24.0];
const EDERER_2: [f64; 6] = [
    1.0,
    0.99689955632968408,
    0.98874411677939578,
    0.97765084194663254,
    0.95205367578467126,
    0.9134332142952567,
];
const EDERER_N_2: [f64; 6] = [16.0, 16.0, 16.0, 16.0, 16.0, 16.0];
// survexp conditional, at ASKED
const COND_1: [f64; 6] = [
    1.0,
    0.99693357397947713,
    0.98794869074590119,
    0.97500538675578174,
    0.94232626742438441,
    0.8786473722242768,
];
const COND_N_1: [f64; 6] = [24.0, 21.0, 18.0, 13.0, 5.0, 1.0];
const COND_2: [f64; 6] = [
    1.0,
    0.9968443103270237,
    0.98804749452831453,
    0.97521845155673426,
    0.93649913078325275,
    0.87580082489343625,
];
const COND_N_2: [f64; 6] = [16.0, 15.0, 14.0, 12.0, 5.0, 2.0];
// cmp.rel grp=1 (causeSpec grp=1, population grp=1)
const CM_TIME_1: [f64; 24] = [
    38.0, 82.0, 99.0, 111.5, 174.5, 297.5, 383.5, 474.0, 540.5, 699.5, 721.5, 766.5, 838.0, 881.0,
    932.5, 1155.5, 1318.0, 1377.5, 1413.5, 1757.5, 1886.0, 2003.0, 2466.0, 2578.5,
];
const CM_DISEASE_1: [f64; 24] = [
    0.04053578773975839,
    0.080906913705420844,
    0.12207704850938958,
    0.12173736955387932,
    0.11997913584455959,
    0.11624605837353222,
    0.11349244273863772,
    0.16211550149704579,
    0.16013984781843296,
    0.15552825287737876,
    0.15479116784407057,
    0.1533988853482646,
    0.21964492909746744,
    0.28684930033471484,
    0.28559441255473206,
    0.27966098762276864,
    0.36064278969258307,
    0.35888658877542301,
    0.35766735488161749,
    0.34452276919374902,
    0.4887690445369936,
    0.63577506650213367,
    0.77590368373856533,
    0.77410957599051233,
];
const CM_DISEASE_VAR_1: [f64; 24] = [
    0.0015944492669753088,
    0.0030513688395563169,
    0.0043654794400948636,
    0.004368866738626318,
    0.0043864209464230409,
    0.0044238086921901997,
    0.004451488552052912,
    0.0063221319065326163,
    0.0063522241323320404,
    0.0064227438142681814,
    0.006434051270537363,
    0.0064554370993225706,
    0.0094346824340057651,
    0.01174346335456259,
    0.011785948116824511,
    0.011987865813013185,
    0.015014265244007232,
    0.01510043311870074,
    0.015160399805887865,
    0.015814451641249463,
    0.022070130930141457,
    0.020329258317695244,
    0.011712147126698805,
    0.011977071291413097,
];
const CM_OTHER_1: [f64; 24] = [
    0.0011308789269082729,
    0.0024264196279124898,
    0.0029229514906103883,
    0.0032626304461206234,
    0.0050208641554402448,
    0.0087539416264668882,
    0.01150755726136116,
    0.014355086738247253,
    0.016330740416859914,
    0.020942335357914402,
    0.021679420391222535,
    0.023071702887027885,
    0.025453110118216472,
    0.026876189861360637,
    0.028131077641343268,
    0.034064502573304213,
    0.038867014228980416,
    0.040623215146140881,
    0.041842449039946897,
    0.054987034727808727,
    0.060863308404169335,
    0.063979835458637557,
    0.073973767241807334,
    0.075767874989863399,
];
const CM_OTHER_VAR_1: [f64; 24] = [
    0.0,
    2.9139335207612804e-09,
    6.041619131842521e-09,
    9.4497447784377522e-09,
    4.8088550198995505e-08,
    2.4682147619389848e-07,
    4.9509225443564757e-07,
    8.4262394591100514e-07,
    1.15149625380821e-06,
    2.1505107895820231e-06,
    2.3462705413120724e-06,
    2.7431769351372487e-06,
    3.5043124380918985e-06,
    4.0227688998936382e-06,
    4.5470596202504758e-06,
    8.0650965142256072e-06,
    1.2168670258225035e-05,
    1.3998080380027255e-05,
    1.5413201198754193e-05,
    3.8219395179635165e-05,
    5.2884265564423971e-05,
    6.2389618499384306e-05,
    0.00011739688886942861,
    0.00013259386673047073,
];
// cmp.rel grp=2 (causeSpec grp=2, population grp=2)
const CM_TIME_2: [f64; 16] = [
    74.0, 313.5, 374.0, 448.5, 782.0, 821.0, 828.0, 863.0, 1085.5, 1097.5, 1267.5, 1536.5, 1624.0,
    1852.5, 2892.5, 2972.5,
];
const CM_DISEASE_2: [f64; 16] = [
    0.060218123975697174,
    0.052772131075950052,
    0.11775374674438566,
    0.11554331354798407,
    0.17759891048234985,
    0.2489567523782219,
    0.32129843367464522,
    0.39269401715008712,
    0.38551775090406476,
    0.38519484730104198,
    0.38020256620886383,
    0.37106790214119867,
    0.51362386554611317,
    0.50680110670500411,
    0.47493400172890993,
    0.47387419041533035,
];
const CM_DISEASE_VAR_2: [f64; 16] = [
    0.0034332275390625,
    0.0034879801933487844,
    0.0068912470874372194,
    0.0069261225318859535,
    0.010402636333398597,
    0.012994852646397371,
    0.014817938674677091,
    0.015935536130392232,
    0.016328861095942056,
    0.016346671916439692,
    0.016623273299156919,
    0.01713539547189713,
    0.021869952370245672,
    0.022541079175353571,
    0.025810182919743033,
    0.025922710114301466,
];
const CM_OTHER_2: [f64; 16] = [
    0.0022818760243028258,
    0.0097278689240495562,
    0.011710538969899664,
    0.013920972166300959,
    0.024410018089077987,
    0.025596819050349058,
    0.025799780611068562,
    0.026948839992770351,
    0.034125106238795708,
    0.034448009841818492,
    0.03944029093399673,
    0.04857495500166318,
    0.051108277311033824,
    0.057931036152151227,
    0.08979814112825589,
    0.090857952441835463,
];
const CM_OTHER_VAR_2: [f64; 16] = [
    0.0,
    2.1657347759015125e-07,
    3.472643943034017e-07,
    5.5410270613355368e-07,
    2.735554222274018e-06,
    3.1169865362190963e-06,
    3.1870576420036255e-06,
    3.6345886795973476e-06,
    9.1096577407976744e-06,
    9.4687666220131817e-06,
    1.6256343877855107e-05,
    3.4684666412047008e-05,
    4.1171746433812325e-05,
    6.4524474636674481e-05,
    0.00030806554119158747,
    0.00031997093284955036,
];

/// The rate table of the script in long form, in days.
fn rate_table() -> RateTable {
    let (mut age, mut sex, mut year, mut rate) = (vec![], vec![], vec![], vec![]);
    for a in 0..11_u32 {
        for (s, label) in ["male", "female"].into_iter().enumerate() {
            for y in 0..9_u32 {
                age.push(f64::from(a) * 3650.0);
                sex.push(label);
                year.push(DAY0 + f64::from(y) * 5.0 * 365.0);
                let male = if s == 0 { 0.35 } else { 0.0 };
                rate.push(
                    math::exp(-10.5 + 0.9 * f64::from(a) + male - 0.06 * f64::from(y)) / 365.0,
                );
            }
        }
    }
    let long = Table::builder()
        .col("age", age)
        .col("sex", sex)
        .col("year", year)
        .col("rate", rate)
        .build()
        .unwrap();
    RateTable::from_long(&long, "rate", Per::person_day())
        .unit(TimeUnit::Days)
        .age("age")
        .factor("sex")
        .calendar("year")
        .extend_ends()
        .build()
        .unwrap()
}

/// The cohort of the script, with sex as the table's labels.
fn cohort() -> Table<'static> {
    let status: Vec<i32> = STATUS.iter().map(|&s| s as i32).collect();
    let sex: Vec<&str> = SEX
        .iter()
        .map(|&s| if s == 1.0 { "male" } else { "female" })
        .collect();
    let grp: Vec<u32> = GRP.iter().map(|&g| g as u32).collect();
    Table::builder()
        .col("time", TIME.to_vec())
        .col("status", status)
        .col("age0", AGE0.to_vec())
        .col("sex", sex)
        .col("date0", DATE0.to_vec())
        .col("grp", grp)
        .build()
        .unwrap()
}

fn surv() -> Surv {
    Surv::right("time", "status").unit(TimeUnit::Days)
}

const RMAP: [(&str, &str); 3] = [("age", "age0"), ("sex", "sex"), ("year", "date0")];

fn close(what: &str, got: f64, want: f64) {
    let scale = want.abs().max(1e-300);
    assert!(
        (got - want).abs() <= TOLERANCE * scale || got == want,
        "{what}: {got} against R's {want}"
    );
}

fn all_close(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
        close(&format!("{what}[{k}]"), g, w);
    }
}

fn check_rs_surv() {
    let fit = RsSurv::new(surv(), RMAP)
        .method(NetMethod::EdererII)
        .strata("grp")
        .fit(&cohort(), &rate_table())
        .unwrap();
    let want = [
        (
            &RS_TIME_1[..],
            &RS_N_RISK_1[..],
            &RS_SURV_1[..],
            &RS_SE_1[..],
            &RS_LOWER_1[..],
            &RS_UPPER_1[..],
        ),
        (
            &RS_TIME_2[..],
            &RS_N_RISK_2[..],
            &RS_SURV_2[..],
            &RS_SE_2[..],
            &RS_LOWER_2[..],
            &RS_UPPER_2[..],
        ),
    ];
    assert_eq!(fit.groups().len(), 2);
    for ((label, got), (time, n_risk, surv, se, lower, upper)) in fit.groups().zip(want) {
        assert_eq!(got.times(), time, "rs.surv {label} times");
        assert_eq!(got.n_at_risk(), n_risk, "rs.surv {label} n.risk");
        all_close(&format!("rs.surv {label} surv"), got.survival(), surv);
        let got_se: Vec<f64> = got.variance().iter().map(|v| v.sqrt()).collect();
        all_close(&format!("rs.surv {label} std.err"), &got_se, se);
        for (k, (g, w)) in got.lower().iter().zip(lower).enumerate() {
            match g {
                Some(g) => close(&format!("rs.surv {label} lower[{k}]"), *g, *w),
                None => assert!(w.is_nan(), "rs.surv {label} lower[{k}]: none against {w}"),
            }
        }
        for (k, (g, w)) in got.upper().iter().zip(upper).enumerate() {
            match g {
                Some(g) => close(&format!("rs.surv {label} upper[{k}]"), *g, *w),
                None => assert!(w.is_nan(), "rs.surv {label} upper[{k}]: none against {w}"),
            }
        }
    }
}

fn check_survexp() {
    let runs = [
        (
            SurvexpMethod::EdererI,
            [(&EDERER_1, &EDERER_N_1), (&EDERER_2, &EDERER_N_2)],
        ),
        (
            SurvexpMethod::Conditional,
            [(&COND_1, &COND_N_1), (&COND_2, &COND_N_2)],
        ),
    ];
    for (method, want) in runs {
        let fit = Survexp::new(surv(), RMAP, ASKED)
            .method(method)
            .strata("grp")
            .fit(&cohort(), &rate_table())
            .unwrap();
        assert_eq!(fit.groups().len(), 2);
        for ((label, got), (surv, n)) in fit.groups().zip(want) {
            assert_eq!(got.times(), &ASKED, "survexp {method:?} {label} times");
            let n: Vec<usize> = n.iter().map(|&n| n as usize).collect();
            assert_eq!(got.n(), n.as_slice(), "survexp {method:?} {label} n.risk");
            let values: Vec<f64> = got.survival().iter().map(|s| s.unwrap()).collect();
            all_close(&format!("survexp {method:?} {label}"), &values, surv);
        }
    }
}

fn check_cmp_rel() {
    let fit = CmpRel::new(surv(), RMAP)
        .strata("grp")
        .fit(&cohort(), &rate_table())
        .unwrap();
    let want = [
        (
            &CM_TIME_1[..],
            &CM_DISEASE_1[..],
            &CM_DISEASE_VAR_1[..],
            &CM_OTHER_1[..],
            &CM_OTHER_VAR_1[..],
        ),
        (
            &CM_TIME_2[..],
            &CM_DISEASE_2[..],
            &CM_DISEASE_VAR_2[..],
            &CM_OTHER_2[..],
            &CM_OTHER_VAR_2[..],
        ),
    ];
    assert_eq!(fit.groups().len(), 2);
    for ((label, got), (time, disease, disease_var, other, other_var)) in fit.groups().zip(want) {
        let at: Vec<usize> = time
            .iter()
            .map(|t| {
                got.times()
                    .iter()
                    .position(|g| g == t)
                    .unwrap_or_else(|| panic!("cmp.rel {label}: no time {t}"))
            })
            .collect();
        let pick = |v: &[f64]| at.iter().map(|&k| v[k]).collect::<Vec<f64>>();
        all_close(
            &format!("cmp.rel {label} disease"),
            &pick(got.disease()),
            disease,
        );
        all_close(
            &format!("cmp.rel {label} disease var"),
            &pick(got.disease_variance()),
            disease_var,
        );
        all_close(&format!("cmp.rel {label} other"), &pick(got.other()), other);
        all_close(
            &format!("cmp.rel {label} other var"),
            &pick(got.other_variance()),
            other_var,
        );
    }
}

/// The rows of each series of `curve` as (time, estimate), in the order the
/// series were added.
fn series_rows(curve: &epistat_core::Curve) -> Vec<(String, Vec<(f64, f64)>)> {
    let mut out: Vec<(String, Vec<(f64, f64)>)> = Vec::new();
    let rows = curve.time().iter().zip(curve.estimate());
    for ((group, state), (&t, &e)) in curve.keys().zip(rows) {
        let key = format!("{group}/{state}");
        match out.last_mut() {
            Some((k, v)) if *k == key => v.push((t, e)),
            _ => out.push((key, vec![(t, e)])),
        }
    }
    out
}

/// Every series of `curve` starts at time 0 at `start`, and the rows after
/// the start are `rest`, one list per series.
fn starts_at_zero(what: &str, curve: &epistat_core::Curve, start: f64, rest: &[Vec<(f64, f64)>]) {
    let series = series_rows(curve);
    assert_eq!(series.len(), rest.len(), "{what}: series");
    for ((key, rows), want) in series.iter().zip(rest) {
        assert_eq!(rows[0], (0.0, start), "{what} {key}: first row");
        let skip = usize::from(want.first().is_some_and(|w| w.0 == 0.0));
        assert_eq!(
            &rows[1..],
            &want[skip..],
            "{what} {key}: rows after the start"
        );
    }
}

#[test]
fn the_curves_start_at_time_zero() {
    let rs = RsSurv::new(surv(), RMAP)
        .method(NetMethod::EdererII)
        .strata("grp")
        .fit(&cohort(), &rate_table())
        .unwrap();
    let rest: Vec<Vec<(f64, f64)>> = rs
        .groups()
        .map(|(_, g)| {
            g.times()
                .iter()
                .copied()
                .zip(g.survival().iter().copied())
                .collect()
        })
        .collect();
    assert!(rest.iter().all(|r| r[0].0 > 0.0));
    starts_at_zero("rs.surv", rs.curve(), 1.0, &rest);

    for method in [SurvexpMethod::EdererI, SurvexpMethod::Conditional] {
        let fit = Survexp::new(surv(), RMAP, ASKED)
            .method(method)
            .strata("grp")
            .fit(&cohort(), &rate_table())
            .unwrap();
        let rest: Vec<Vec<(f64, f64)>> = fit
            .groups()
            .map(|(_, g)| {
                g.times()
                    .iter()
                    .copied()
                    .zip(g.survival().iter().map(|s| s.unwrap()))
                    .collect()
            })
            .collect();
        starts_at_zero(&format!("survexp {method:?}"), fit.curve(), 1.0, &rest);
    }

    let cm = CmpRel::new(surv(), RMAP)
        .strata("grp")
        .fit(&cohort(), &rate_table())
        .unwrap();
    let rest: Vec<Vec<(f64, f64)>> = cm
        .groups()
        .flat_map(|(_, g)| {
            let t = g.times();
            [
                t.iter().copied().zip(g.disease().iter().copied()).collect(),
                t.iter().copied().zip(g.other().iter().copied()).collect(),
            ]
        })
        .collect();
    starts_at_zero("cmp.rel", cm.curve(), 0.0, &rest);
}

#[test]
fn rs_surv_matches_relsurv() {
    check_rs_surv();
}

#[test]
fn survexp_matches_survival() {
    check_survexp();
}

#[test]
fn cmp_rel_matches_relsurv() {
    check_cmp_rel();
}
