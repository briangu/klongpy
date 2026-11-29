// Compile with rustc -O. Accumulate f64 in row order in both scalar controls.
use std::env;
use std::fmt::Debug;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn measure<T: Debug>(operation: impl Fn() -> T, samples: usize) {
    let answer = operation();
    let batch = |count| {
        let start = Instant::now();
        for _ in 0..count {
            black_box(operation());
        }
        start.elapsed()
    };
    let mut count = 1;
    while batch(count) < Duration::from_millis(5) {
        count *= 2;
    }
    let seconds: Vec<_> = (0..samples)
        .map(|_| batch(count).as_secs_f64() / f64::from(count))
        .collect();
    println!(r#"{{"answer":{answer:?},"reps":{count},"seconds":{seconds:?}}}"#);
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let rows: usize = args[1].parse().unwrap();
    let samples: usize = args[2].parse().unwrap();
    let trade = |position: usize| {
        if args[3] == "clustered" {
            32 * (position % (rows / 32)) + position / (rows / 32)
        } else {
            position
        }
    };
    let price: Vec<_> = (0..rows)
        .map(trade)
        .map(|i| 100.0 + 0.125 * ((17 * i) % 257) as f64)
        .collect();
    let size: Vec<_> = (0..rows)
        .map(trade)
        .map(|i| 1.0 + ((13 * i) % 31) as f64)
        .collect();
    let symbol: Vec<_> = (0..rows)
        .map(trade)
        .map(|i| {
            if args[3] == "skewed" && i % 64 >= 32 {
                0
            } else {
                i % 32
            }
        })
        .collect();
    measure(
        || {
            let products: Vec<_> = black_box(&price)
                .iter()
                .zip(black_box(&size))
                .map(|(p, q)| p * q)
                .collect();
            black_box(&products).iter().sum::<f64>()
        },
        samples,
    );
    measure(
        || {
            black_box(&price)
                .iter()
                .zip(black_box(&size))
                .map(|(p, q)| p * q)
                .sum::<f64>()
        },
        samples,
    );
    measure(
        || {
            let mut value = 0.0;
            let mut volume = 0.0;
            for (p, q) in black_box(&price).iter().zip(black_box(&size)) {
                value += p * q;
                volume += q;
            }
            value / volume
        },
        samples,
    );
    measure(
        || {
            let mut value = [0.0; 32];
            let mut volume = [0.0; 32];
            for ((p, q), &key) in black_box(&price)
                .iter()
                .zip(black_box(&size))
                .zip(black_box(&symbol))
            {
                value[key] += p * q;
                volume[key] += q;
            }
            std::array::from_fn::<_, 32, _>(|key| value[key] / volume[key])
        },
        samples,
    );
    measure(
        || {
            let mut values = [0.0; 32];
            let mut volumes = [0.0; 32];
            let mut key = symbol[0];
            let mut value = 0.0;
            let mut volume = 0.0;
            for ((p, q), &next) in black_box(&price)
                .iter()
                .zip(black_box(&size))
                .zip(black_box(&symbol))
            {
                if next != key {
                    values[key] += value;
                    volumes[key] += volume;
                    key = next;
                    value = 0.0;
                    volume = 0.0;
                }
                value += p * q;
                volume += q;
            }
            values[key] += value;
            volumes[key] += volume;
            std::array::from_fn::<_, 32, _>(|key| values[key] / volumes[key])
        },
        samples,
    );
}
