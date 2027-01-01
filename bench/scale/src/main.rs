//! Time, gain from threads and peak memory of one method on one size:
//!
//! ```text
//! epistat-scale METHOD ROWS [REPS]
//! ```
//!
//! `RAYON_NUM_THREADS` sets the threads. The data are made in memory before
//! the clock starts and hold only the columns that the method reads. After
//! the timed repetitions the method runs once more with the allocations
//! counted. The line printed is the method, rows, threads, repetitions, the
//! least, median and greatest seconds, the bytes of the input, the peak
//! bytes allocated beside it, all bytes and allocations, and a hash of the
//! result, which is the same for two builds that give the same bits.
//! `run.sh` runs every method.

mod alloc;
mod data;
mod methods;

use std::time::Instant;

#[global_allocator]
static ALLOCATOR: alloc::Counting = alloc::Counting;

fn main() {
    let mut args = std::env::args().skip(1);
    let method = args.next().expect("a method, or `list`");
    if method == "list" {
        for name in methods::NAMES {
            println!("{name}");
        }
        return;
    }
    let n: usize = args.next().expect("rows").parse().expect("a whole number");
    let reps: usize = args
        .next()
        .map_or(3, |r| r.parse().expect("a whole number"));
    let job = methods::job(&method, n);
    let mut seconds = Vec::new();
    for _ in 0..reps {
        let start = Instant::now();
        std::hint::black_box((job.run)());
        seconds.push(start.elapsed().as_secs_f64());
    }
    let (hash, count) = alloc::counted(|| (job.run)());
    seconds.sort_by(f64::total_cmp);
    let at = |i: usize| seconds.get(i).copied().unwrap_or(f64::NAN);
    println!(
        "{method},{n},{},{reps},{:.4},{:.4},{:.4},{},{},{},{},{hash:016x}",
        rayon::current_num_threads(),
        at(0),
        at(reps / 2),
        at(reps.saturating_sub(1)),
        job.input,
        count.peak,
        count.bytes,
        count.calls,
    );
}
