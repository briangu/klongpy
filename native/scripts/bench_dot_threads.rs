//! Resident dot-product worker experiment. Build and invocation in docs/performance.md.
use std::hint::black_box;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

type Flt = f64;
#[allow(dead_code)]
#[path = "../klong-core/src/reduce.rs"]
mod reduce;

#[derive(Clone, Copy)]
enum Operation {
    Dot,
    Read,
}

impl Operation {
    fn tile(self, a: &[f64], b: &[f64]) -> u64 {
        match self {
            Self::Dot => reduce::product_sum(a, b).to_bits(),
            Self::Read => a
                .iter()
                .zip(b)
                .fold(0, |v, (x, y)| v ^ x.to_bits() ^ y.to_bits()),
        }
    }

    fn combine(self, x: u64, y: u64) -> u64 {
        match self {
            Self::Dot => (f64::from_bits(x) + f64::from_bits(y)).to_bits(),
            Self::Read => x ^ y,
        }
    }

    fn first(self, a: f64, b: f64) -> u64 {
        match self {
            Self::Dot => (a * b).to_bits(),
            Self::Read => a.to_bits() ^ b.to_bits(),
        }
    }
}

// Only subdivide at edges of the production reduction tree.
fn partition(lo: usize, hi: usize, count: usize, out: &mut Vec<std::ops::Range<usize>>) {
    if count == 1 {
        out.push(lo..hi);
    } else {
        let mid = lo + reduce::split(hi - lo).expect("too few elements for this many workers");
        partition(lo, mid, count / 2, out);
        partition(mid, hi, count / 2, out);
    }
}

fn measure(mut run: impl FnMut() -> u64, expected: u64) -> (usize, Vec<f64>) {
    assert_eq!(run(), expected);
    let mut batch = |count| {
        let start = Instant::now();
        for _ in 0..count {
            black_box(run());
        }
        start.elapsed().as_secs_f64()
    };
    let mut count = 1;
    while batch(count) < 0.010 {
        count *= 2;
    }
    (count, (0..9).map(|_| batch(count) / count as f64).collect())
}

fn bench(op: Operation, a: &[f64], b: &[f64], workers: usize) -> (usize, Vec<f64>) {
    let expected = match op {
        Operation::Dot => reduce::dot(a, b).to_bits(),
        Operation::Read => op.tile(a, b),
    };
    if workers == 1 {
        return measure(
            || match op {
                Operation::Dot => reduce::dot(black_box(a), black_box(b)).to_bits(),
                Operation::Read => op.tile(black_box(a), black_box(b)),
            },
            expected,
        );
    }

    let mut ranges = Vec::new();
    partition(1, a.len(), workers, &mut ranges);
    thread::scope(|scope| {
        let (results, responses) = mpsc::channel();
        let mut starts = Vec::new();
        for (i, range) in ranges.iter().enumerate().skip(1) {
            let (start, jobs) = mpsc::channel::<()>();
            let results = results.clone();
            let (x, y) = (&a[range.clone()], &b[range.clone()]);
            starts.push(start);
            scope.spawn(move || {
                while jobs.recv().is_ok() {
                    results
                        .send((i, op.tile(black_box(x), black_box(y))))
                        .unwrap();
                }
            });
        }
        let (x, y) = (&a[ranges[0].clone()], &b[ranges[0].clone()]);
        let mut partials = vec![0; workers];
        measure(
            || {
                for start in &starts {
                    start.send(()).unwrap();
                }
                let first = op.first(black_box(a[0]), black_box(b[0]));
                partials[0] = op.tile(black_box(x), black_box(y));
                for _ in &starts {
                    let (i, part) = responses.recv().unwrap();
                    partials[i] = part;
                }
                let mut n = workers;
                while n > 1 {
                    for i in 0..n / 2 {
                        partials[i] = op.combine(partials[2 * i], partials[2 * i + 1]);
                    }
                    n /= 2;
                }
                op.combine(first, partials[0])
            },
            expected,
        )
    })
}

fn main() {
    println!("elements,operation,workers,repetitions,median_us,logical_GB_s,samples_us");
    for n in [4_096, 65_536, 262_144, 1_000_000, 8_000_000, 32_000_000] {
        let a: Vec<_> = (0..n).map(|i| (i % 257) as f64 * 0.11 - 14.0).collect();
        let b: Vec<_> = (0..n).map(|i| (i % 113) as f64 * 0.23 - 12.0).collect();
        for (name, op) in [("dot", Operation::Dot), ("read_xor", Operation::Read)] {
            for workers in [1, 2, 4, 8] {
                let (reps, samples) = bench(op, &a, &b, workers);
                let mut sorted = samples.clone();
                sorted.sort_by(f64::total_cmp);
                let t = sorted[sorted.len() / 2];
                let times = samples
                    .iter()
                    .map(|x| format!("{:.3}", x * 1e6))
                    .collect::<Vec<_>>()
                    .join(" ");
                println!(
                    "{n},{name},{workers},{reps},{:.3},{:.2},{times}",
                    t * 1e6,
                    16.0 * n as f64 / t / 1e9
                );
            }
        }
    }
}
