//! Exercise pool creation through the same CLI entry point used by Klong programs.
#![cfg(feature = "speed")]
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, process::Command};

fn check_workers(n: usize, cap: usize, options: &[&str], expected: usize) {
    let expr = format!("a::{n}#0.5;b::{n}#2.0;+/a*b");
    let run = Command::new(env!("CARGO_BIN_EXE_kg"))
        .env_remove("KLONG_DOT_PROFILE")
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

#[test]
fn calibrated_sizes_switch_width_and_preserve_the_reduction() {
    let kg = env!("CARGO_BIN_EXE_kg");
    let digest: String = Sha256::digest(fs::read(kg).unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let file = std::env::temp_dir().join(format!("kg-dot-profile-{}.json", std::process::id()));
    let snapshot = format!("sha256:{}", "a".repeat(64));
    let mut profile = json!({"format":"kg.dot.v1","model_snapshot":snapshot,
                              "kg_sha256":digest,"sizes":[[32769,3],[65537,2]]});
    fs::write(&file, profile.to_string()).unwrap();
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    let expr = "check(n)::{[a b p];a::n#[1.0e16 0.125 -1.0e16];b::n#[0.1 -0.5];p::a*b;(.json(+/p))~.json(+/a*b)}";
    let run = |cap, program: &str| {
        Command::new(kg)
            .env("KLONG_DOT_PROFILE", &file)
            .env("KLONG_NUM_THREADS", cap)
            .args(["--stats", "-e", program])
            .output()
            .unwrap()
    };
    for (cap, size, expected) in [
        ("8", 32769, 3),
        ("8", 65537, 2),
        ("8", 32770, 1),
        ("1", 32769, 1),
    ] {
        let result = run(
            cap,
            &format!("{expr};r::check(32769);s::check(65537);r&s&check({size})"),
        );
        let err = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{err}");
        assert_eq!(String::from_utf8_lossy(&result.stdout).trim(), "1");
        assert!(
            err.contains(&format!(
                "dot workers on last call: {}",
                expected.min(available)
            )),
            "{err}"
        );
    }
    profile["kg_sha256"] = json!("0".repeat(64));
    fs::write(&file, profile.to_string()).unwrap();
    let stale = run("8", "1");
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("different kg executable"));
    profile["sizes"] = json!([[32769, 2], [32769, 1]]);
    fs::write(&file, profile.to_string()).unwrap();
    let duplicate = run("8", "1");
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("unique positive pair counts"));
    fs::remove_file(file).unwrap();
}
