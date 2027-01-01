//! Made-up tables, seeded and generated in memory: many people, few
//! covariates, whole-day times with many ties, a rare exposure, families of
//! one to four, and weights.

use epistat::prelude::*;

/// SplitMix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self) -> f64 {
        ((self.bits() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    pub fn exp(&mut self) -> f64 {
        -self.uniform().ln()
    }

    pub fn below(&mut self, k: u64) -> u64 {
        self.bits() % k
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.uniform() < p
    }
}

/// One exposed person in this many.
const RARE: f64 = 20.0;
/// Ten years of follow-up in days.
const HORIZON: f64 = 3652.0;

pub struct People {
    pub family: Vec<u32>,
    pub exposed: Vec<bool>,
    pub age: Vec<f64>,
    pub x1: Vec<f64>,
    pub x2: Vec<f64>,
    pub sex: Vec<u32>,
    pub region: Vec<u32>,
    pub stratum: Vec<u32>,
    pub set: Vec<u32>,
    pub weight: Vec<f64>,
    pub count: Vec<u32>,
    pub day: Vec<f64>,
    pub event: Vec<i32>,
    pub cost: Vec<f64>,
    pub ill: Vec<bool>,
    pub score: Vec<f64>,
}

pub fn people(n: usize) -> People {
    let mut rng = Rng::new(20_270_101);
    macro_rules! room {
        ($($field:ident),*) => { People { $($field: Vec::with_capacity(n)),* } };
    }
    let mut p = room!(
        family, exposed, age, x1, x2, sex, region, stratum, set, weight, count, day, event, cost,
        ill, score
    );
    let (mut family, mut left, mut shared) = (0u32, 0u64, 0.0);
    for i in 0..n {
        if left == 0 {
            left = 1 + rng.below(4);
            family += 1;
            shared = 0.3 * rng.normal();
        }
        left -= 1;
        let age = (rng.uniform() * 18.0 * 4.0).floor() / 4.0;
        let (x1, sex, region) = (rng.normal(), rng.below(2) as u32, rng.below(5) as u32);
        let x2 = f64::from(u8::from(rng.chance(0.3)));
        let exposed = rng.chance((1.0 + 0.3 * x1).clamp(0.1, 2.0) / RARE);
        let risk = 0.2 * x1 + 0.3 * x2 + shared + if exposed { 0.5 } else { 0.0 };
        let (first, second) = (rng.exp() * 9000.0 / risk.exp(), rng.exp() * 30_000.0);
        let censor = (rng.uniform() * 1.5 * HORIZON).min(HORIZON);
        let end = first.min(second).min(censor);
        p.event.push(if end == censor {
            0
        } else if end == first {
            1
        } else {
            2
        });
        p.day.push(end.ceil().max(1.0));
        p.family.push(family);
        p.exposed.push(exposed);
        p.age.push(age);
        p.x1.push(x1);
        p.x2.push(x2);
        p.sex.push(sex);
        p.region.push(region);
        p.stratum.push((age / 2.0) as u32 * 10 + region * 2 + sex);
        p.set.push((i / 5) as u32);
        p.weight.push(if exposed {
            1.0
        } else {
            1.0 / (1 + rng.below(4)) as f64
        });
        p.count.push(1 + rng.below(3) as u32);
        p.cost.push(if rng.chance(0.25) {
            0.0
        } else {
            (1000.0 * risk.exp() * rng.exp()).round()
        });
        p.ill.push(rng.chance(1.0 / (1.0 + (2.5 - risk).exp())));
        p.score.push(risk + rng.normal());
    }
    p
}

/// The bytes of the columns of `table`.
pub fn bytes(table: &Table<'_>) -> usize {
    table
        .iter()
        .map(|(_, column)| {
            let n = column.len();
            match column.kind().to_string().as_str() {
                "bool" => n,
                "i32" | "u32" | "factor" => 4 * n,
                _ => 8 * n,
            }
        })
        .sum()
}

pub const PERIODS: usize = 6;

/// A panel of six periods, one unit in twenty first treated in period 3, 4
/// or 5; `n` rows by unit and period. `since` is the time since a unit's
/// index period, which the untreated have as well.
pub fn panel(n: usize) -> Table<'static> {
    let mut rng = Rng::new(20_270_102);
    let units = n / PERIODS;
    let (mut unit, mut family, mut period, mut first, mut index, mut since, mut treated) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut x1, mut x2, mut x3, mut y, mut w) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut code, mut left) = (0u32, 0);
    for i in 0..units {
        if left == 0 {
            left = 1 + rng.below(4);
            code += 1;
        }
        left -= 1;
        let (a, b) = (
            f64::from(u8::from(rng.chance(0.4))),
            f64::from(u8::from(rng.chance(0.2))),
        );
        let c = (rng.uniform() * 20.0).floor();
        let is = rng.chance((1.0 + 0.5 * a) / RARE);
        let g = 3 + rng.below(3) as i64;
        let (u, weight) = (
            rng.normal(),
            if is {
                1.0
            } else {
                0.25 * (1 + rng.below(4)) as f64
            },
        );
        for t in 1..=PERIODS as i64 {
            let effect = if is && t >= g { 1.0 } else { 0.0 };
            unit.push(i as u32);
            family.push(code);
            period.push(t);
            first.push(is.then_some(g));
            index.push(g);
            since.push(t - g);
            treated.push(is);
            x1.push(a);
            x2.push(b);
            x3.push(c);
            y.push(u + 0.3 * t as f64 * (1.0 + 0.2 * a) + 0.01 * c + effect + 0.5 * rng.normal());
            w.push(weight);
        }
    }
    Table::builder()
        .col("unit", unit)
        .col("family", family)
        .col("period", period)
        .col("first", first)
        .col("index", index)
        .col("since", since)
        .col("treated", treated)
        .col("x1", x1)
        .col("x2", x2)
        .col("x3", x3)
        .col("y", y)
        .col("w", w)
        .build()
        .expect("panel")
}

/// A repeated cross-section of two periods, each person seen once.
pub fn sections(n: usize) -> Table<'static> {
    let mut rng = Rng::new(20_270_103);
    let (mut post, mut treated) = (vec![], vec![]);
    let (mut x1, mut x2, mut x3, mut y, mut w) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let (a, b) = (rng.normal(), f64::from(u8::from(rng.chance(0.2))));
        let c = (rng.uniform() * 20.0).floor();
        let (is, late) = (rng.chance((1.0 + 0.3 * b) / RARE), rng.chance(0.5));
        post.push(u32::from(late));
        treated.push(is);
        y.push(
            0.5 * a + f64::from(u8::from(late)) + f64::from(u8::from(is && late)) + rng.normal(),
        );
        x1.push(a);
        x2.push(b);
        x3.push(c);
        w.push(0.25 * (1 + rng.below(4)) as f64);
    }
    Table::builder()
        .col("post", post)
        .col("treated", treated)
        .col("x1", x1)
        .col("x2", x2)
        .col("x3", x3)
        .col("y", y)
        .col("w", w)
        .build()
        .expect("sections")
}

/// Stays in three states, well, ill and dead, `n` people with about 1.4 rows
/// each.
pub fn stays(n: usize) -> Table<'static> {
    let mut rng = Rng::new(20_270_104);
    let (mut id, mut family, mut start, mut stop, mut from, mut to) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let day = |x: f64| x.ceil().max(1.0);
        let (ill, dead) = (day(rng.exp() * 5000.0), day(rng.exp() * 20_000.0));
        let censor = day((rng.uniform() * 1.5 * HORIZON).min(HORIZON));
        let mut add = |a: f64, b: f64, f: u32, t: i32| {
            id.push(i as u32);
            family.push((i / 2) as u32);
            start.push(a);
            stop.push(b);
            from.push(f);
            to.push(t);
        };
        if ill < dead && ill < censor {
            add(0.0, ill, 1, 2);
            let end = ill + day(rng.exp() * 8000.0);
            add(
                ill,
                end.min(censor.max(ill + 1.0)),
                2,
                if end <= censor { 3 } else { 0 },
            );
        } else {
            add(0.0, dead.min(censor), 1, if dead <= censor { 3 } else { 0 });
        }
    }
    Table::builder()
        .col("id", id)
        .col("family", family)
        .col("start", start)
        .col("stop", stop)
        .col("from", from)
        .col("to", to)
        .build()
        .expect("stays")
}

/// A person table for risk-set matching: one case in fifty, with birth days
/// over twenty years, and sex and one of 98 areas as exact keys.
pub fn cohort(n: usize) -> Table<'static> {
    let mut rng = Rng::new(20_270_105);
    let (mut birth, mut index, mut out, mut sex, mut area, mut year) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let born = 7_000 + rng.below(7_300) as i64;
        let case = rng.chance(0.02);
        birth.push(born);
        index.push(case.then(|| born + 200 + rng.below(6_000) as i64));
        out.push(
            rng.chance(0.05)
                .then(|| born + 100 + rng.below(7_000) as i64),
        );
        sex.push(rng.below(2) as u32);
        area.push(rng.below(98) as u32);
        year.push(f64::from(1950 + rng.below(30) as u32));
    }
    Table::builder()
        .col("id", (0..n as u32).collect::<Vec<_>>())
        .unix_days("birth", birth)
        .unix_days("index", &index[..])
        .unix_days("out", &out[..])
        .col("sex", sex)
        .col("area", area)
        .col("parent", year)
        .build()
        .expect("cohort")
}
