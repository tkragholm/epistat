//! The system allocator, counting while asked to: the bytes live and their
//! peak since the count began, and the bytes and the number of allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};

pub struct Counting;

static ON: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

fn grown(by: usize) {
    let by = by as i64;
    let live = LIVE.fetch_add(by, Relaxed) + by;
    PEAK.fetch_max(live, Relaxed);
}

// SAFETY: every call is passed on to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ON.load(Relaxed) {
            grown(layout.size());
            BYTES.fetch_add(layout.size() as u64, Relaxed);
            CALLS.fetch_add(1, Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ON.load(Relaxed) {
            grown(layout.size());
            BYTES.fetch_add(layout.size() as u64, Relaxed);
            CALLS.fetch_add(1, Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ON.load(Relaxed) {
            LIVE.fetch_sub(layout.size() as i64, Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new: usize) -> *mut u8 {
        if ON.load(Relaxed) {
            LIVE.fetch_sub(layout.size() as i64, Relaxed);
            grown(new);
            BYTES.fetch_add(new as u64, Relaxed);
            CALLS.fetch_add(1, Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new) }
    }
}

/// What `f` allocated beyond what was live when it began.
#[derive(Debug, Clone, Copy)]
pub struct Count {
    pub peak: i64,
    pub bytes: u64,
    pub calls: u64,
}

pub fn counted<R>(f: impl FnOnce() -> R) -> (R, Count) {
    LIVE.store(0, Relaxed);
    PEAK.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    CALLS.store(0, Relaxed);
    ON.store(true, Relaxed);
    let out = f();
    ON.store(false, Relaxed);
    let count = Count {
        peak: PEAK.load(Relaxed),
        bytes: BYTES.load(Relaxed),
        calls: CALLS.load(Relaxed),
    };
    (out, count)
}
