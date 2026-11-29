//! Size-dependent scheduling for standalone kg. The pool only sees borrowed
//! numeric slices. The interpreter and its reference-counted values stay on the caller.
use super::system_config::Cache;
use klong_core::{reduce, Flt};
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

const PARALLEL_PAIRS: usize = 262_144;
const PAIRS_PER_TASK: usize = 65_536;
const MAX_THREADS: usize = 8;

static CACHES: OnceLock<Vec<Cache>> = OnceLock::new();
static THREADS: OnceLock<usize> = OnceLock::new();
// Reuse each calibrated width when a workload alternates between vector sizes.
static POOLS: [OnceLock<Option<ThreadPool>>; MAX_THREADS] =
    [const { OnceLock::new() }; MAX_THREADS];

// Previously exported exact-size profiles remain loadable.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    format: String,
    model_snapshot: String,
    kg_sha256: String,
    sizes: Vec<(usize, usize)>,
}

static PROFILE: OnceLock<Profile> = OnceLock::new();
static LAST_WORKERS: AtomicUsize = AtomicUsize::new(0);

fn executable_digest() -> std::io::Result<String> {
    let mut reader = BufReader::new(File::open(std::env::current_exe()?)?);
    let mut hash = Sha256::new();
    loop {
        let bytes = reader.fill_buf()?;
        if bytes.is_empty() {
            break;
        }
        hash.update(bytes);
        let count = bytes.len();
        reader.consume(count);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub(super) fn load_profile(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    install_profile(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

pub(super) fn install_calibration(
    model_snapshot: String,
    kg_sha256: String,
    sizes: Vec<(usize, usize)>,
) -> Result<(), Box<dyn std::error::Error>> {
    install_profile(Profile {
        format: "kg.dot.v1".into(),
        model_snapshot,
        kg_sha256,
        sizes,
    })
}

fn install_profile(mut p: Profile) -> Result<(), Box<dyn std::error::Error>> {
    if p.format != "kg.dot.v1" {
        return Err("expected kg.dot.v1".into());
    }
    if !super::system_config::valid_snapshot(&p.model_snapshot) {
        return Err("invalid model snapshot fingerprint".into());
    }
    p.sizes.sort_unstable_by_key(|entry| entry.0);
    if p.sizes.is_empty()
        || p.sizes
            .iter()
            .any(|&(n, w)| n == 0 || !(1..=MAX_THREADS).contains(&w))
        || p.sizes.windows(2).any(|ab| ab[0].0 == ab[1].0)
    {
        return Err("expected unique positive pair counts with 1 to 8 workers".into());
    }
    if executable_digest()? != p.kg_sha256 {
        return Err("profile was calibrated for a different kg executable".into());
    }
    PROFILE.set(p).map_err(|_| "profile already loaded".into())
}

pub(super) fn set_caches(caches: Vec<Cache>) {
    if !caches.is_empty() {
        CACHES.get_or_init(|| caches);
    }
}

pub(super) fn kernel() -> fn(&[Flt], &[Flt]) -> Flt {
    if PROFILE.get().is_some() {
        profiled
    } else if CACHES.get().is_some() {
        model_dot
    } else {
        adaptive
    }
}

pub(super) fn profile_stats() {
    if let Some(profile) = PROFILE.get() {
        eprintln!("dot model: {}", profile.model_snapshot);
    } else if CACHES.get().is_some() {
        eprintln!("dot policy: CPU cache topology");
    } else {
        return;
    }

    eprintln!(
        "dot workers on last call: {}",
        LAST_WORKERS.load(Ordering::Relaxed)
    );
}

pub(super) fn limit_threads(max: usize) {
    THREADS.get_or_init(|| max.min(thread_limit()));
}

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
    POOLS
        .iter()
        .filter_map(|slot| slot.get()?.as_ref())
        .map(ThreadPool::current_num_threads)
        .sum()
}

fn default_tasks(pairs: usize, threads: usize) -> usize {
    if pairs >= PARALLEL_PAIRS && pairs / PAIRS_PER_TASK >= threads {
        threads
    } else {
        1
    }
}

fn adaptive(a: &[Flt], b: &[Flt]) -> Flt {
    if a.len() < PARALLEL_PAIRS {
        return reduce::dot(a, b);
    }
    let threads = *THREADS.get_or_init(thread_limit);
    if default_tasks(a.len(), threads) == 1 {
        return reduce::dot(a, b);
    }
    pooled_dot(a, b, threads).0
}

/// Both input vectors are read once. If they fit a modeled level, there is
/// little reason to involve more cores than share that cache. Keep enough
/// work in each partition to amortize dispatch even when the data streams.
fn model_workers(pairs: usize, threads: usize, caches: &[Cache]) -> usize {
    let input_bytes = pairs.saturating_mul(2 * size_of::<Flt>());
    let local_cores = caches
        .iter()
        .find(|cache| input_bytes <= cache.capacity_bytes.get())
        .map_or(threads, |cache| cache.shared_by_cores.get());
    threads.min(local_cores).min(pairs / PAIRS_PER_TASK).max(1)
}

fn model_dot(a: &[Flt], b: &[Flt]) -> Flt {
    let threads = *THREADS.get_or_init(thread_limit);
    let workers = model_workers(
        a.len(),
        threads,
        CACHES.get().expect("configured CPU caches"),
    );
    let (result, workers) = pooled_dot(a, b, workers);
    LAST_WORKERS.store(workers, Ordering::Relaxed);
    result
}

fn profiled(a: &[Flt], b: &[Flt]) -> Flt {
    let p = PROFILE.get().expect("installed dot profile");
    let threads = *THREADS.get_or_init(thread_limit);
    let tasks = match p.sizes.binary_search_by_key(&a.len(), |entry| entry.0) {
        Ok(i) => p.sizes[i].1.min(threads),
        Err(_) => default_tasks(a.len(), threads),
    };
    let (result, workers) = pooled_dot(a, b, tasks);
    LAST_WORKERS.store(workers, Ordering::Relaxed);
    result
}

fn pooled_dot(a: &[Flt], b: &[Flt], workers: usize) -> (Flt, usize) {
    if workers > 1 {
        let pool = POOLS[workers - 1]
            .get_or_init(|| ThreadPoolBuilder::new().num_threads(workers).build().ok());
        if let Some(pool) = pool {
            let sum = a[0] * b[0] + pool.install(|| partial(&a[1..], &b[1..], workers));
            return (sum, workers);
        }
    }
    (reduce::dot(a, b), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_preserves_serial_grain_and_uses_one_cache_instance() {
        let caches: Vec<Cache> = serde_json::from_value(serde_json::json!([
            {"level":2,"kind":"unified","scope":"cluster","capacity_bytes":8388608,"shared_by_cores":4},
            {"level":3,"kind":"unified","scope":"complex","capacity_bytes":16777216,"shared_by_cores":6}
        ])).unwrap();
        let pairs_at_l2 = 8388608 / (2 * size_of::<Flt>());
        let pairs_at_l3 = 16777216 / (2 * size_of::<Flt>());
        assert_eq!(model_workers(2 * PAIRS_PER_TASK - 1, 8, &caches), 1);
        assert_eq!(model_workers(2 * PAIRS_PER_TASK, 8, &caches), 2);
        assert_eq!(model_workers(pairs_at_l2, 8, &caches), 4);
        assert_eq!(model_workers(pairs_at_l2 + 1, 8, &caches), 6);
        assert_eq!(model_workers(pairs_at_l3 + 1, 8, &caches), 8);
        assert_eq!(model_workers(pairs_at_l3 + 1, 3, &caches), 3);
    }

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
