//! Exercise pool creation through the same CLI entry point used by Klong programs.
#![cfg(feature = "speed")]
use std::process::Command;

fn check_workers(n: usize, cap: usize, options: &[&str], expected: usize) {
    let expr = format!("a::{n}#0.5;b::{n}#2.0;+/a*b");
    let run = Command::new(env!("CARGO_BIN_EXE_kg"))
        .env("KLONG_NUM_THREADS", cap.to_string())
        .args(options)
        .args(["--stats", "-e", &expr])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{err}");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        format!("{n}.0")
    );
    assert!(
        err.lines()
            .any(|line| line == format!("dot pool: {expected} workers")),
        "{err}"
    );
}

#[test]
fn size_cap_and_heap_budget_control_worker_creation() {
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = available.min(8);
    let threshold = 262_144.max(threads * 65_536);
    check_workers(threshold - 1, 8, &[], 0);
    check_workers(threshold, 8, &[], if threads > 1 { threads } else { 0 });
    check_workers(threshold, 1, &[], 0);
    check_workers(threshold, 8, &["--heap-limit", "24M"], 0);
}
