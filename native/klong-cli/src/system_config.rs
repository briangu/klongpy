//! A trusted startup program returns a versioned dictionary. Keep the original
//! Klong value for applications, and validate the fields native consumers use.
use super::{Opts, HEAP, RESERVE};
use klong_core::Value;
use klong_host::HostPlatform;
use klong_rt::Runtime;
use serde::Deserialize;
use std::num::{NonZeroU8, NonZeroUsize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct System {
    format: String,
    #[serde(default)]
    facts: Facts,
    model_snapshot: Option<String>,
    #[serde(default)]
    runtime: Settings,
}

// A slice of the physical model for the cores available to this process.
#[derive(Default, Deserialize)]
struct Facts {
    #[serde(default)]
    cpu: Cpu,
}

#[derive(Default, Deserialize)]
struct Cpu {
    #[serde(default)]
    caches: Vec<Cache>,
}

#[derive(Deserialize)]
pub(super) struct Cache {
    pub level: NonZeroU8,
    pub kind: CacheKind,
    pub scope: String,
    pub capacity_bytes: NonZeroUsize,
    pub shared_by_cores: NonZeroUsize,
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(super) enum CacheKind {
    Instruction,
    Data,
    Unified,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    threads: Option<NonZeroUsize>,
    dot: Option<Calibration>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(feature = "speed"), allow(dead_code))]
struct Calibration {
    kg_sha256: String,
    sizes: Vec<(usize, usize)>,
}

pub(super) fn valid_snapshot(id: &str) -> bool {
    id.strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn evaluate(rt: &mut Runtime<HostPlatform>, path: &str, o: &Opts) -> Result<System, String> {
    let source = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let encode = rt.interp.global(".json").ok_or("missing .json")?;
    rt.set_program(path);
    if o.heap_limit > 0 {
        HEAP.set_limit(HEAP.used() + o.heap_limit, RESERVE);
    }
    HEAP.fail_every(o.fail_every);
    let result = rt.run(&source, path);
    HEAP.set_limit(0, 0);
    HEAP.fail_every(0);
    rt.set_program("");
    let value = result
        .map_err(|e| e.render())?
        .ok_or("expected a system dictionary")?;
    if !matches!(value, Value::Dict(_)) {
        return Err("expected a kg.system.v1 dictionary as the last expression".into());
    }
    let encoded = rt
        .interp
        .apply(&encode, vec![value.clone()], Some(1))
        .map_err(|e| e.render())?;
    let Value::Str(json) = encoded else {
        return Err("expected JSON text".into());
    };
    let mut system: System = serde_json::from_str(json.as_str()).map_err(|e| e.to_string())?;
    if system.format != "kg.system.v1" {
        return Err("expected format kg.system.v1".into());
    }
    if system
        .model_snapshot
        .as_deref()
        .is_some_and(|id| !valid_snapshot(id))
    {
        return Err("invalid model snapshot fingerprint".into());
    }
    let caches = &mut system.facts.cpu.caches;
    if caches.iter().any(|c| c.scope.trim().is_empty()) {
        return Err("each CPU cache needs a sharing scope".into());
    }
    // The original Klong dictionary still contains every level, including instruction caches.
    caches.retain(|c| c.kind != CacheKind::Instruction);
    caches.sort_unstable_by_key(|c| c.level);
    if caches.windows(2).any(|pair| pair[0].level == pair[1].level) {
        return Err(
            "supply one data or unified cache per level for this execution placement".into(),
        );
    }
    rt.interp
        .define_global(".sysconfig", value)
        .map_err(|e| e.render())?;
    Ok(system)
}

pub(super) fn configure(rt: &mut Runtime<HostPlatform>, o: &Opts) -> Result<(), String> {
    let system = if let Some(path) = &o.system_config {
        Some(evaluate(rt, path, o).map_err(|e| format!("{path}: {e}"))?)
    } else {
        rt.interp
            .define_global(".sysconfig", Value::dict(Default::default()))
            .map_err(|e| e.render())?;
        None
    };
    if let Some(limit) = system.as_ref().and_then(|s| s.runtime.threads) {
        let available = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let _threads = limit.get().min(available);
        #[cfg(feature = "speed")]
        super::dot::limit_threads(_threads);
        #[cfg(feature = "duckdb")]
        rt.shared.platform.borrow().set_sql_threads(_threads);
    }
    #[cfg(feature = "speed")]
    if o.heap_limit == 0 && o.fail_every == 0 {
        use super::dot;
        let calibrated = system.and_then(|s| {
            dot::set_caches(s.facts.cpu.caches);
            s.runtime.dot.map(|dot| (s.model_snapshot, dot))
        });
        if let Some((snapshot, calibration)) = calibrated {
            let snapshot = snapshot.ok_or("runtime.dot requires model_snapshot")?;
            dot::install_calibration(snapshot, calibration.kg_sha256, calibration.sizes)
                .map_err(|e| format!("runtime.dot: {e}"))?;
        } else if !o.memfs {
            if let Some(path) = std::env::var_os("KLONG_DOT_PROFILE") {
                dot::load_profile(std::path::Path::new(&path))
                    .map_err(|e| format!("KLONG_DOT_PROFILE: {e}"))?;
            }
        }
        rt.interp.dot_kernel = dot::kernel();
    }
    #[cfg(not(feature = "speed"))]
    if system.is_some_and(|s| s.runtime.dot.is_some()) {
        return Err("runtime.dot requires a kg build with the speed feature".into());
    }
    Ok(())
}
