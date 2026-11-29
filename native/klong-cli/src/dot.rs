//! Size-dependent scheduling for standalone kg. The pool only sees borrowed
//! numeric slices. The interpreter and its reference-counted values stay on the caller.
use klong_core::{reduce, Flt};
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use std::sync::OnceLock;

const PARALLEL_PAIRS: usize = 262_144;
const PAIRS_PER_TASK: usize = 65_536;
const MAX_THREADS: usize = 8;

static THREADS: OnceLock<usize> = OnceLock::new();
static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();

fn thread_limit() -> usize {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    let limit = std::env::var("KLONG_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(MAX_THREADS);
    available.min(limit).min(MAX_THREADS)
}

fn partial(a: &[Flt], b: &[Flt], tasks: usize) -> Flt {
    if tasks <= 1 {
        return reduce::product_sum(a, b);
    }
    let Some(mid) = reduce::split(a.len()) else {
        return reduce::product_sum(a, b);
    };
    let (al, ar) = a.split_at(mid);
    let (bl, br) = b.split_at(mid);
    let (left, right) = rayon_core::join(
        || partial(al, bl, tasks / 2),
        || partial(ar, br, tasks - tasks / 2),
    );
    left + right
}

pub(super) fn pool_size() -> usize {
    POOL.get()
        .and_then(Option::as_ref)
        .map_or(0, ThreadPool::current_num_threads)
}

pub(super) fn adaptive(a: &[Flt], b: &[Flt]) -> Flt {
    if a.len() < PARALLEL_PAIRS {
        return reduce::dot(a, b);
    }
    let threads = *THREADS.get_or_init(thread_limit);
    if threads <= 1 || a.len() / PAIRS_PER_TASK < threads {
        return reduce::dot(a, b);
    }
    match POOL.get_or_init(|| ThreadPoolBuilder::new().num_threads(threads).build().ok()) {
        Some(pool) => a[0] * b[0] + pool.install(|| partial(&a[1..], &b[1..], threads)),
        None => reduce::dot(a, b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_odd_sized_dots_preserve_serial_bits() {
        let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let n = PARALLEL_PAIRS + 3;
        let a: Vec<_> = [1e16, -1e16, 0.3, 0.125, -3.4]
            .into_iter()
            .cycle()
            .take(n)
            .collect();
        let b: Vec<_> = [1.25, 0.1, -0.5].into_iter().cycle().take(n).collect();
        std::thread::scope(|scope| {
            for drop in 0..3 {
                let (a, b) = (&a[drop..], &b[drop..]);
                let pool = &pool;
                scope.spawn(move || {
                    let expected = reduce::dot(a, b);
                    let got = a[0] * b[0] + pool.install(|| partial(&a[1..], &b[1..], 3));
                    assert_eq!(got.to_bits(), expected.to_bits());
                });
            }
        });
    }
}
