//! Deterministic allocation-failure injection during construction (`Counting::fail_after` / `fail_every` / `set_limit`).
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ops::Deref;
use std::sync::{Mutex, MutexGuard};

use klong_core::sym::Interner;
use klong_core::value::take_deferred;
use klong_core::{Config, Interp, Kind, NoHooks};
#[cfg(feature = "bigint")]
use klong_core::Value;
use klong_rt::heap::Counting;
use klong_rt::memfs::MemFs;
#[cfg(feature = "files")]
use klong_rt::Mode;
use klong_rt::{FileSystem, Platform, Runtime};

static COUNTING: Counting<System> = Counting::new(System);

thread_local! {
    static IN_FAULT_TEST: Cell<bool> = const { Cell::new(false) };
}

struct ScopedHeap;

impl Deref for ScopedHeap {
    type Target = Counting<System>;
    fn deref(&self) -> &Self::Target {
        &COUNTING
    }
}

unsafe impl GlobalAlloc for ScopedHeap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if IN_FAULT_TEST.try_with(|c| c.get()).unwrap_or(false) {
            unsafe { COUNTING.alloc(layout) }
        } else {
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if IN_FAULT_TEST.try_with(|c| c.get()).unwrap_or(false) {
            unsafe { COUNTING.dealloc(ptr, layout) }
        } else {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if IN_FAULT_TEST.try_with(|c| c.get()).unwrap_or(false) {
            unsafe { COUNTING.realloc(ptr, layout, new_size) }
        } else {
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }
}

#[global_allocator]
static HEAP: ScopedHeap = ScopedHeap;

static TEST_LOCK: Mutex<()> = Mutex::new(());

struct TestGuard {
    _lock: MutexGuard<'static, ()>,
}

impl TestGuard {
    fn acquire() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        COUNTING.fail_every(0);
        COUNTING.fail_after(0);
        COUNTING.set_limit(0, 0);
        COUNTING.reset_counters();
        let _ = IN_FAULT_TEST.try_with(|c| c.set(true));
        Self { _lock: lock }
    }
}

impl Drop for TestGuard {
    fn drop(&mut self) {
        let _ = IN_FAULT_TEST.try_with(|c| c.set(false));
        COUNTING.fail_every(0);
        COUNTING.fail_after(0);
        COUNTING.set_limit(0, 0);
    }
}

#[derive(Default)]
struct Board {
    fs: MemFs,
}

impl Platform for Board {
    fn now_us(&self) -> u64 {
        0
    }
    fn wall_clock(&self) -> Option<f64> {
        None
    }
    fn idle(&mut self) {}
    fn console_read(&mut self, _buf: &mut [u8]) -> usize {
        0
    }
    fn console_write(&mut self, _bytes: &[u8]) {}
    fn fs(&mut self) -> Option<&mut dyn FileSystem> {
        Some(&mut self.fs)
    }
}

fn new_rt() -> Runtime<Board> {
    Runtime::new(Board::default(), Config::default(), None)
}

fn assert_clean_recovery(rt: &mut Runtime<Board>) {
    assert!(take_deferred().is_none(), "deferred error leaked after OOM unwind");
    let v = rt
        .run("1+1", "<recover>")
        .expect("recovery evaluation failed")
        .expect("recovery evaluation returned None");
    assert_eq!(v.as_int(), Some(2));
}

fn assert_plain_avg_recovery(rt: &mut Runtime<Board>) {
    assert_eq!(rt.interp.current_module(), None);
    let avg = rt
        .run(":avg", "<recover-avg>")
        .expect(":avg recovery failed")
        .expect(":avg returned None");
    assert_eq!(rt.interp.format(&avg), ":avg");
}

fn assert_synced_module_recovery(rt: &mut Runtime<Board>, expected_mod: &str) {
    match rt.interp.current_module() {
        None => {
            let avg = rt
                .run(":avg", "<recover-avg>")
                .expect(":avg recovery failed")
                .expect(":avg returned None");
            assert_eq!(rt.interp.format(&avg), ":avg");
        }
        Some(active) => {
            assert_eq!(active, expected_mod);
            let avg = rt
                .run(":avg", "<recover-avg-mod>")
                .expect(":avg recovery in module failed")
                .expect(":avg returned None");
            assert_eq!(rt.interp.format(&avg), format!(":avg`{expected_mod}"));
            rt.run(".module(0)", "<recover-exit-mod>").expect(".module(0) recovery failed");
            assert_plain_avg_recovery(rt);
        }
    }
}

#[test]
fn realloc_crossing_large_boundary_is_gated_by_fail_after_and_reserve() {
    let _guard = TestGuard::acquire();
    let local = Counting::new(System);
    let small = Layout::from_size_align(256, 8).unwrap();

    // Growing 256 -> 512 has new_size - old = 256 < LARGE, but new_size = 512 >= LARGE.
    local.fail_every(1);
    let p = unsafe { local.alloc(small) };
    assert!(!p.is_null(), "small (<512 B) allocation should succeed");
    let q = unsafe { local.realloc(p, small, 512) };
    assert!(q.is_null(), "realloc crossing LARGE must be gated by fail_every");
    assert_eq!(local.failed(), 1);
    local.fail_every(0);
    unsafe { local.dealloc(p, small) };

    // One-shot fail_after(1) refuses the 256 -> 512 realloc and disarms itself.
    local.reset_counters();
    local.fail_after(1);
    let p = unsafe { local.alloc(small) };
    assert!(!p.is_null());
    let q = unsafe { local.realloc(p, small, 512) };
    assert!(q.is_null(), "realloc crossing LARGE must trigger fail_after(1)");
    assert_eq!(local.large_count(), 1);
    let q2 = unsafe { local.realloc(p, small, 512) };
    assert!(!q2.is_null(), "disarmed fail_after must allow retry");
    unsafe { local.dealloc(q2, Layout::from_size_align(512, 8).unwrap()) };

    // Reserve check also applies when new_size >= LARGE.
    local.set_limit(900, 400); // reserve = 400 => large blocks cannot push used above 500
    let p = unsafe { local.alloc(small) }; // used = 256
    assert!(!p.is_null());
    let q = unsafe { local.realloc(p, small, 512) }; // 256 + 512 = 768 > 500
    assert!(q.is_null(), "realloc crossing LARGE must respect reserve");
    local.set_limit(0, 0);
    unsafe { local.dealloc(p, small) };
}

#[test]
fn fail_after_sweep_across_constructions_unwinds_as_memory_and_recovers() {
    let _guard = TestGuard::acquire();
    let mut rt = new_rt();

    let list_200 = format!(
        "[;{}]",
        (0..200).map(|i| i.to_string()).collect::<Vec<_>>().join(";")
    );
    let dict_100 = format!(
        ":{{;{}}}",
        (0..100)
            .map(|i| format!("\"k{i}\";{i}"))
            .collect::<Vec<_>>()
            .join(";")
    );
    let locals_200 = format!(
        "{{[{}];1}}",
        (0..200)
            .map(|i| format!("a{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let params_200 = format!(
        "fn200({})::{{p0}}",
        (0..200)
            .map(|i| format!("p{i}"))
            .collect::<Vec<_>>()
            .join(";")
    );
    let destruct_64 = format!(
        "[{}]::!64",
        (0..64)
            .map(|i| format!("d{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let head_destruct_200 = format!(
        "{{[{}]::!200;1}}",
        (0..200)
            .map(|i| format!("h{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let prog_200 = format!(
        "{{{}}}",
        (0..200)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(";")
    );
    let qual_127 = (0..127).map(|_| "a").collect::<Vec<_>>().join(".");
    let str_1000 = format!("\"{}\"", "x".repeat(1000));

    #[allow(unused_mut)]
    let mut cases: Vec<(&str, String, Option<Kind>)> = vec![
        ("expr_list_200", list_200, None),
        ("py_repr_amend", "[1]:=[;1;(200#1)]".into(), Some(Kind::Type)),
        ("iota_200", "!200".into(), None),
        ("take_200", "200#1".into(), None),
        ("deep_nest_100", "(100{,x}:*1)".into(), None),
        ("shape_of_deep_100", "^(100{,x}:*1)".into(), None),
        ("py_repr_reshape", "((-2),(200#1)):^1".into(), Some(Kind::Range)),
        ("expr_dict_100", dict_100, None),
        ("str_1000", str_1000, None),
        ("qual_127", qual_127, Some(Kind::Name)),
        ("locals_200", locals_200, None),
        ("params_200", params_200, None),
        ("destruct_64", destruct_64, None),
        ("head_destruct_200", head_destruct_200, None),
        ("prog_200", prog_200, None),
    ];
    #[cfg(feature = "tables")]
    {
        cases.push((
            "table_build_index_insert",
            "t::.table(:{;\"k\";!200;\"v\";200#1});.index(t;,\"k\");.insert(t;[200 1]);#t".into(),
            None,
        ));
    }

    for (name, prog, expected_err) in &cases {
        HEAP.fail_every(0);
        HEAP.fail_after(0);
        HEAP.set_limit(0, 0);
        HEAP.reset_counters();

        match rt.run(prog, "<baseline>") {
            Ok(_) if expected_err.is_none() => {}
            Err(e) if Some(e.kind) == *expected_err => {}
            Ok(v) => panic!("baseline {name} unexpected Ok({:?})", v.as_ref().map(|x| x.describe())),
            Err(e) => panic!("baseline {name} unexpected Err({e:?})"),
        }
        let large_total = HEAP.large_count();
        assert!(large_total > 0, "{name} should perform at least 1 large allocation");

        let mut saw_oom = false;
        for k in 1..=large_total {
            HEAP.fail_after(k);
            let res = rt.run(prog, "<sweep>");
            HEAP.fail_after(0);
            match res {
                Ok(_) if expected_err.is_none() => {}
                Err(e) if e.kind == Kind::Memory => {
                    saw_oom = true;
                }
                Err(e) if Some(e.kind) == *expected_err => {}
                Ok(v) => panic!("{name} at k={k} unexpected Ok({:?})", v.as_ref().map(|x| x.describe())),
                Err(e) => panic!("{name} at k={k} unexpected Err({e:?})"),
            }
            assert_clean_recovery(&mut rt);
        }
        assert!(saw_oom, "{name} never hit Kind::Memory across k=1..={large_total}");
    }

    // Verify dictionary/global state in the same Runtime remains intact.
    let check = rt
        .run("okd:::{;\"x\";42};okd@\"x\"", "<state>")
        .unwrap()
        .unwrap();
    assert_eq!(check.as_int(), Some(42));
}

#[cfg(feature = "bigint")]
#[test]
fn bigint_alloc_failure_unwinds_cleanly_and_recovers() {
    let _guard = TestGuard::acquire();
    let mut rt = new_rt();

    // Normal 2^1000 works without limits and also stays below LARGE under fail_every(1).
    let ok_plain = rt.run("2^1000", "<small-big-plain>").ok().flatten();
    assert!(matches!(ok_plain, Some(Value::Big(_))));

    HEAP.fail_every(1);
    let ok = rt.run("2^1000", "<small-big>");
    HEAP.fail_every(0);
    assert!(matches!(ok, Ok(Some(Value::Big(_)))));

    // 2^10000 exceeds LARGE: fail_every(1), fail_after(1), and tight heap limit all return Kind::Memory.
    HEAP.fail_every(1);
    let err = match rt.run("2^10000", "<big-fail-every>") {
        Err(e) => e,
        Ok(_) => panic!("expected Memory error for 2^10000 under fail_every(1)"),
    };
    HEAP.fail_every(0);
    assert_eq!(err.kind, Kind::Memory);
    assert_clean_recovery(&mut rt);

    HEAP.fail_after(1);
    let err = match rt.run("2^10000", "<big-fail-after>") {
        Err(e) => e,
        Ok(_) => panic!("expected Memory error for 2^10000 under fail_after(1)"),
    };
    HEAP.fail_after(0);
    assert_eq!(err.kind, Kind::Memory);
    assert_clean_recovery(&mut rt);

    // Now that fail_after disarmed, 2^10000 succeeds in the same Runtime.
    let big = match rt.run("2^10000", "<big-ok>") {
        Ok(Some(v)) => v,
        Ok(None) => panic!("expected BigInt"),
        Err(e) => panic!("2^10000 failed: {e:?}"),
    };
    assert!(matches!(big, Value::Big(_)));

    // Heap limit below 2^100000's workspace also returns Kind::Memory.
    HEAP.set_limit(HEAP.used() + 24 * 1024, 16 * 1024);
    let err = match rt.run("2^100000", "<big-limit>") {
        Err(e) => e,
        Ok(_) => panic!("expected Memory error for 2^100000 under tight heap limit"),
    };
    HEAP.set_limit(0, 0);
    assert_eq!(err.kind, Kind::Memory);
    assert_clean_recovery(&mut rt);

    // BigInt formatting ($ and format_value) under tight heap limits and fault injection
    // returns Kind::Memory instead of aborting inside num_bigint::BigInt::to_string().
    let huge = rt.run("2^100000", "<huge-big>").unwrap().unwrap();
    HEAP.set_limit(HEAP.used() + 32 * 1024, 16 * 1024);
    let fmt_err = klong_core::fmt::format_value(&rt.interp.syms, &huge, false)
        .expect_err("expected Memory error formatting 2^100000 under 32K headroom");
    HEAP.set_limit(0, 0);
    assert_eq!(fmt_err.kind, Kind::Memory);

    let med = rt.run("2^10000", "<med-big>").unwrap().unwrap();
    for k in 1..=6 {
        HEAP.fail_after(k);
        let res = klong_core::fmt::format_value(&rt.interp.syms, &med, false);
        HEAP.fail_after(0);
        if let Err(e) = res {
            assert_eq!(e.kind, Kind::Memory);
        }
    }

    // `$` operator on BigInt under tight heap limit returns Kind::Memory.
    HEAP.set_limit(HEAP.used() + 20 * 1024, 16 * 1024);
    let dollar_err = match rt.run("$2^10000", "<big-dollar-limit>") {
        Err(e) => e,
        Ok(_) => panic!("expected Memory error for $2^10000 under 20K limit"),
    };
    HEAP.set_limit(0, 0);
    assert_eq!(dollar_err.kind, Kind::Memory);
    assert_clean_recovery(&mut rt);

    // BigInt ratio (`a%b`) on huge operands returns Kind::Memory under fail_every/fail_after/heap_limit.
    let _ = rt.run("ra::2^100000; rb::(2^100000)+1", "<ratio-setup>").unwrap();
    HEAP.fail_every(1);
    let ratio_res = rt.run("ra%rb", "<ratio-fail-every>");
    HEAP.fail_every(0);
    let ratio_err = match ratio_res {
        Err(e) => e,
        Ok(_) => panic!("expected Memory error for ratio under fail_every(1)"),
    };
    assert_eq!(ratio_err.kind, Kind::Memory);
    assert_clean_recovery(&mut rt);

    HEAP.fail_after(1);
    let ratio_res2 = rt.run("ra%rb", "<ratio-fail-after>");
    HEAP.fail_after(0);
    let ratio_err2 = match ratio_res2 {
        Err(e) => e,
        Ok(_) => panic!("expected Memory error for ratio under fail_after(1)"),
    };
    assert_eq!(ratio_err2.kind, Kind::Memory);
    assert_clean_recovery(&mut rt);

    HEAP.set_limit(HEAP.used() + 24 * 1024, 16 * 1024);
    let ratio_res3 = rt.run("ra%rb", "<ratio-limit>");
    HEAP.set_limit(0, 0);
    let ratio_err3 = match ratio_res3 {
        Err(e) => e,
        Ok(_) => panic!("expected Memory error for ratio under tight heap limit"),
    };
    assert_eq!(ratio_err3.kind, Kind::Memory);
    assert_clean_recovery(&mut rt);
}

#[test]
fn rank2_matrix_py_repr_does_not_corrupt_with_undefined_under_fail_after() {
    let _guard = TestGuard::acquire();
    let mut rt = new_rt();
    let _ = rt
        .run("mi::(2,100):^!200; mf::(2,100):^(!200)*1.0", "<mat-setup>")
        .unwrap();
    for var in ["mi", "mf"] {
        for expr in [format!(".fmt(\"{{:1.2}}\";,{var})"), format!(".fmt(\"{{:1.2}}\";[;{var}])")] {
            for k in 1..=12 {
                HEAP.fail_after(k);
                let res = rt.run(&expr, "<mat-fmt>");
                HEAP.fail_after(0);
                let err = match res {
                    Err(e) => e,
                    Ok(_) => panic!("expected Type or Memory error at k={k} for {expr}"),
                };
                assert!(
                    matches!(err.kind, Kind::Type | Kind::Memory),
                    "unexpected error kind {:?} for {expr}",
                    err.kind
                );
                assert!(
                    !err.message.contains(":undefined"),
                    "OOM corrupted matrix py_repr with :undefined at k={k}: {}",
                    err.message
                );
                assert_clean_recovery(&mut rt);
            }
        }
    }
}

#[cfg(feature = "bigint")]
#[test]
fn bigint_ratio_idiv_rem_heap_limit_sweep_unwinds_cleanly() {
    let _guard = TestGuard::acquire();
    let mut rt = new_rt();
    let _ = rt
        .run(
            "a50::2^50000; b50::(2^50000)+1; c50::(2^49999)+1;\
             a100::2^100000; b100::(2^100000)+1; c100::(2^99999)+1;\
             a200::2^200000; b200::(2^200000)+1; c200::(2^199999)+1",
            "<sweep-setup>",
        )
        .unwrap();
    let exprs = [
        "a50%b50",
        "a50:%c50",
        "a50!c50",
        "a100%b100",
        "a100:%c100",
        "a100!c100",
        "a200%b200",
        "a200:%c200",
        "a200!c200",
    ];
    let limits_kb = [16, 32, 48, 64, 80, 96, 112, 120, 128, 144, 160, 192, 224, 256, 320];
    for kb in limits_kb {
        for expr in exprs {
            let base = HEAP.used();
            HEAP.set_limit(base + kb * 1024, 16 * 1024);
            let res = rt.run(expr, "<big-sweep>");
            HEAP.set_limit(0, 0);
            match res {
                Ok(_) => {}
                Err(e) => assert_eq!(e.kind, Kind::Memory, "{expr} at {kb}K failed with {e:?}"),
            }
            assert_clean_recovery(&mut rt);
        }
    }
}

#[cfg(feature = "bigint")]
#[test]
fn json_bigint_oom_never_produces_partial_json() {
    let _guard = TestGuard::acquire();
    let mut rt = new_rt();
    let _ = rt.run("a::2^100000", "<json-setup>").unwrap();

    for k in 1..=12 {
        HEAP.fail_after(k);
        let res = rt.run(".json([;1;a])", "<json-fail-after>");
        HEAP.fail_after(0);
        match res {
            Ok(Some(Value::Str(s))) => {
                assert_ne!(s.as_str(), "[1,]", "partial JSON leaked at k={k}");
                assert!(s.as_str().starts_with("[1,") && s.as_str().ends_with(']'));
            }
            Ok(other) => panic!("unexpected .json result at k={k}: {:?}", other.map(|v| v.describe())),
            Err(e) => assert_eq!(e.kind, Kind::Memory, "unexpected error at k={k}: {e:?}"),
        }
        assert_clean_recovery(&mut rt);
    }

    HEAP.set_limit(HEAP.used() + 32 * 1024, 16 * 1024);
    let err = match rt.run(".json([;1;a])", "<json-limit>") {
        Err(e) => e,
        Ok(_) => panic!("expected Memory error from .json([;1;2^100000]) under 32K headroom"),
    };
    HEAP.set_limit(0, 0);
    assert_eq!(err.kind, Kind::Memory);
    assert_clean_recovery(&mut rt);

    // `.unjson` of a 20,001-digit integer under fail_after 1..=40, fail_every 1..=25, and tight heap limit.
    let unjson_lit = format!(".unjson(\"1{}\")", "0".repeat(20_000));
    for k in 1..=40 {
        HEAP.fail_after(k);
        let res = rt.run(&unjson_lit, "<unjson-fail-after>");
        HEAP.fail_after(0);
        match res {
            Ok(Some(Value::Big(_))) => {}
            Ok(other) => panic!("unexpected .unjson result at fail_after={k}: {:?}", other.map(|v| v.describe())),
            Err(e) => assert_eq!(e.kind, Kind::Memory, "at fail_after={k} got {e:?}"),
        }
        assert_clean_recovery(&mut rt);
    }
    for k in 1..=25 {
        HEAP.fail_every(k);
        let res = rt.run(&unjson_lit, "<unjson-fail-every>");
        HEAP.fail_every(0);
        match res {
            Ok(Some(Value::Big(_))) => {}
            Ok(other) => panic!("unexpected .unjson result at fail_every={k}: {:?}", other.map(|v| v.describe())),
            Err(e) => assert_eq!(e.kind, Kind::Memory, "at fail_every={k} got {e:?}"),
        }
        assert_clean_recovery(&mut rt);
    }
    for kb in [20usize, 24, 32] {
        HEAP.set_limit(HEAP.used() + kb * 1024, 16 * 1024);
        let err = match rt.run(&unjson_lit, "<unjson-limit>") {
            Err(e) => e,
            Ok(_) => panic!("expected Memory error in .unjson under {kb}K limit"),
        };
        HEAP.set_limit(0, 0);
        assert_eq!(err.kind, Kind::Memory, "at {kb}K got {err:?}");
        assert_clean_recovery(&mut rt);
    }
}

#[cfg(feature = "bigint")]
#[test]
fn lexer_bigint_literal_oom_returns_memory_error() {
    let _guard = TestGuard::acquire();
    let mut rt = new_rt();
    let lit = format!("1{}", "0".repeat(20_000));
    let colon_lit = format!(":1{}", "0".repeat(20_000));
    for kb in [20usize, 24, 32] {
        for expr in [&lit, &colon_lit] {
            HEAP.set_limit(HEAP.used() + kb * 1024, 16 * 1024);
            let err = match rt.run(expr, "<lex-big>") {
                Err(e) => e,
                Ok(_) => panic!("expected Memory error lexing 20001-digit integer under {kb}K heap limit"),
            };
            HEAP.set_limit(0, 0);
            assert_eq!(err.kind, Kind::Memory, "at {kb}K got {err:?}");
            assert_clean_recovery(&mut rt);
        }
    }
    for kb in [48usize, 64] {
        HEAP.set_limit(HEAP.used() + kb * 1024, 16 * 1024);
        let res = rt.run(&lit, "<lex-big-relaxed>");
        HEAP.set_limit(0, 0);
        match res {
            Ok(Some(Value::Big(_))) => {}
            Ok(other) => panic!("unexpected Ok at {kb}K: {:?}", other.map(|v| v.describe())),
            Err(e) => assert_eq!(e.kind, Kind::Memory, "at {kb}K got {e:?}"),
        }
        assert_clean_recovery(&mut rt);
    }
    for expr in [&lit, &colon_lit] {
        let mut saw_oom = false;
        for k in 1..=40 {
            HEAP.fail_after(k);
            let res = rt.run(expr, "<lex-big-fail-after>");
            HEAP.fail_after(0);
            match res {
                Ok(Some(Value::Big(_))) => {}
                Ok(other) => panic!("unexpected Ok at fail_after={k}: {:?}", other.map(|v| v.describe())),
                Err(e) => {
                    assert_eq!(e.kind, Kind::Memory, "at fail_after={k} got {e:?}");
                    saw_oom = true;
                }
            }
            assert_clean_recovery(&mut rt);
        }
        assert!(saw_oom, "expected at least one Kind::Memory across fail_after 1..=40");

        let mut saw_every_oom = false;
        for k in 1..=25 {
            HEAP.fail_every(k);
            let res = rt.run(expr, "<lex-big-fail-every>");
            HEAP.fail_every(0);
            match res {
                Ok(Some(Value::Big(_))) => {}
                Ok(other) => panic!("unexpected Ok at fail_every={k}: {:?}", other.map(|v| v.describe())),
                Err(e) => {
                    assert_eq!(e.kind, Kind::Memory, "at fail_every={k} got {e:?}");
                    saw_every_oom = true;
                }
            }
            assert_clean_recovery(&mut rt);
        }
        assert!(saw_every_oom, "expected at least one Kind::Memory across fail_every 1..=25");
    }
}

#[test]
fn d_amend_rank2_rhs_oom_does_not_leak_undefined() {
    let _guard = TestGuard::acquire();
    let mut rt = new_rt();
    for k in 1..=15 {
        HEAP.fail_after(k);
        let res = rt.run("[1]:=((2,100):^!200)", "<d-amend-oom>");
        HEAP.fail_after(0);
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("expected Type or Memory error for rank-2 RHS amend at k={k}"),
        };
        assert!(
            matches!(err.kind, Kind::Type | Kind::Memory),
            "unexpected error kind {:?} at k={k}",
            err.kind
        );
        assert!(
            !err.message.contains(":undefined"),
            "OOM leaked :undefined into d_amend error at k={k}: {}",
            err.message
        );
        assert_clean_recovery(&mut rt);
    }
}

#[test]
fn construction_try_new_unwinds_cleanly_under_alloc_failure() {
    let _guard = TestGuard::acquire();
    HEAP.fail_every(0);
    HEAP.fail_after(0);
    HEAP.set_limit(0, 0);

    // Interner::try_new under fail_after(1..=4) and fail_every(1)
    HEAP.fail_every(1);
    let err = match Interner::try_new() {
        Err(e) => e,
        Ok(_) => panic!("expected Interner::try_new to fail under fail_every(1)"),
    };
    HEAP.fail_every(0);
    assert_eq!(err.kind, Kind::Memory);

    let mut saw_interner_oom = false;
    for k in 1..=4 {
        HEAP.fail_after(k);
        let res = Interner::try_new();
        HEAP.fail_after(0);
        match res {
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e.kind, Kind::Memory);
                saw_interner_oom = true;
            }
        }
    }
    assert!(saw_interner_oom, "Interner::try_new never hit Kind::Memory");

    // Interp::try_new under fail_after(1..=4) and fail_every(1)
    HEAP.fail_every(1);
    let err = match Interp::try_new(Config::default(), Box::new(NoHooks)) {
        Err(e) => e,
        Ok(_) => panic!("expected Interp::try_new to fail under fail_every(1)"),
    };
    HEAP.fail_every(0);
    assert_eq!(err.kind, Kind::Memory);

    let mut saw_interp_oom = false;
    for k in 1..=4 {
        HEAP.fail_after(k);
        let res = Interp::try_new(Config::default(), Box::new(NoHooks));
        HEAP.fail_after(0);
        match res {
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e.kind, Kind::Memory);
                saw_interp_oom = true;
            }
        }
    }
    assert!(saw_interp_oom, "Interp::try_new never hit Kind::Memory");

    // Measure baseline large allocations for Runtime::try_new
    HEAP.reset_counters();
    let baseline = Runtime::try_new(Board::default(), Config::default(), None)
        .expect("baseline Runtime::try_new failed");
    drop(baseline);
    let large_total = HEAP.large_count();
    assert!(large_total > 0, "Runtime::try_new should perform large allocations");

    // Sweep fail_after(1..=large_total) on Runtime::try_new
    let mut saw_rt_oom = false;
    for k in 1..=large_total {
        HEAP.fail_after(k);
        let res = Runtime::try_new(Board::default(), Config::default(), None);
        HEAP.fail_after(0);
        match res {
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e.kind, Kind::Memory, "at k={k} got {e:?}");
                saw_rt_oom = true;
            }
        }
        assert!(take_deferred().is_none(), "deferred error leaked at k={k}");
    }
    assert!(saw_rt_oom, "Runtime::try_new never hit Kind::Memory across k=1..={large_total}");

    // fail_every(1) on Runtime::try_new
    HEAP.fail_every(1);
    let err = match Runtime::try_new(Board::default(), Config::default(), None) {
        Err(e) => e,
        Ok(_) => panic!("expected Runtime::try_new to fail under fail_every(1)"),
    };
    HEAP.fail_every(0);
    assert_eq!(err.kind, Kind::Memory);
    assert!(take_deferred().is_none());

    // Tight heap limit on Runtime::try_new
    HEAP.set_limit(HEAP.used() + 512, 256);
    let err = match Runtime::try_new(Board::default(), Config::default(), None) {
        Err(e) => e,
        Ok(_) => panic!("expected Runtime::try_new to fail under tight heap limit"),
    };
    HEAP.set_limit(0, 0);
    assert_eq!(err.kind, Kind::Memory);
    assert!(take_deferred().is_none());

    // After disarming, Runtime::try_new succeeds and evaluates 1+1 == 2.
    let mut rt = Runtime::try_new(Board::default(), Config::default(), None)
        .expect("Runtime::try_new recovery failed");
    assert_clean_recovery(&mut rt);
}

#[test]
fn wide_call_alloc_failure_unwinds_cleanly_and_recovers() {
    let _guard = TestGuard::acquire();
    HEAP.fail_every(0);
    HEAP.fail_after(0);
    HEAP.set_limit(0, 0);
    let mut rt = new_rt();

    let args_60 = (0..60).map(|i| i.to_string()).collect::<Vec<_>>().join(";");
    let written_wide = format!(".fmt(\"{{}}\";{args_60})");
    let proj_wide = format!("p::.fmt(\"{{}}\";;{args_60}); p(0)");
    let apply_fast_wide = ".fmt@([\"{}\"],!59)".to_string();
    let apply_slow_wide = format!("p::.fmt(\"{{}}\";;{args_60}); p@[0]");
    let apply_slow_keep_wide = "p2::.fmt(\"{}\";;;0); p2@(!59)".to_string();

    let cases: [(&str, &str, bool); 5] = [
        ("written_wide", &written_wide, false),
        ("proj_wide", &proj_wide, false),
        ("apply_fast_wide", &apply_fast_wide, false),
        ("apply_slow_wide", &apply_slow_wide, false),
        ("apply_slow_keep_wide", &apply_slow_keep_wide, false),
    ];

    for (name, expr, may_succeed) in cases {
        HEAP.reset_counters();
        let base_res = rt.run(expr, "<wide-baseline>");
        match &base_res {
            Ok(_) if may_succeed => {}
            Err(e) if !may_succeed && e.kind == Kind::Type => {}
            Ok(v) => panic!("baseline {name} unexpected Ok({:?})", v.as_ref().map(|x| x.describe())),
            Err(e) => panic!("baseline {name} unexpected Err({e:?})"),
        }
        assert_eq!(rt.interp.frame_state_snapshot(), (0, 0, 0, 0, 0));
        let large_total = HEAP.large_count();
        assert!(large_total > 0, "{name} should perform at least 1 large allocation");

        let mut saw_oom = false;
        for k in 1..=large_total {
            HEAP.fail_after(k);
            let res = rt.run(expr, "<wide-fail-after>");
            HEAP.fail_after(0);
            match res {
                Ok(_) if may_succeed => {}
                Err(e) if e.kind == Kind::Memory => {
                    saw_oom = true;
                }
                Err(e) if !may_succeed && e.kind == Kind::Type => {}
                Ok(v) => panic!("{name} at fail_after={k} unexpected Ok({:?})", v.as_ref().map(|x| x.describe())),
                Err(e) => panic!("{name} at fail_after={k} unexpected Err({e:?})"),
            }
            assert_eq!(
                rt.interp.frame_state_snapshot(),
                (0, 0, 0, 0, 0),
                "{name} leaked frame/slot state at fail_after={k}"
            );
            assert_clean_recovery(&mut rt);
        }
        assert!(saw_oom, "{name} never hit Kind::Memory across fail_after=1..={large_total}");

        for stride in [1usize, 6, 10] {
            HEAP.fail_every(stride);
            let res = rt.run(expr, "<wide-fail-every>");
            HEAP.fail_every(0);
            match res {
                Ok(_) if may_succeed => {}
                Err(e) if e.kind == Kind::Memory => {}
                Err(e) if !may_succeed && e.kind == Kind::Type => {}
                Ok(v) => panic!("{name} at fail_every={stride} unexpected Ok({:?})", v.as_ref().map(|x| x.describe())),
                Err(e) => panic!("{name} at fail_every={stride} unexpected Err({e:?})"),
            }
            assert_eq!(
                rt.interp.frame_state_snapshot(),
                (0, 0, 0, 0, 0),
                "{name} leaked frame/slot state at fail_every={stride}"
            );
            assert_clean_recovery(&mut rt);
        }
    }
}

#[test]
fn collect_many_statements_oom_unwinds_cleanly() {
    let _guard = TestGuard::acquire();
    HEAP.fail_every(0);
    HEAP.fail_after(0);
    HEAP.set_limit(0, 0);
    let mut rt = new_rt();

    let stmts_60 = (0..60).map(|i| i.to_string()).collect::<Vec<_>>().join(";");
    rt.interp.collect = Some(Vec::new());
    HEAP.reset_counters();
    let base = rt.run(&stmts_60, "<collect-baseline>").expect("baseline collect failed");
    assert_eq!(base.and_then(|v| v.as_int()), Some(59));
    assert_eq!(rt.interp.collect.as_ref().map(Vec::len), Some(60));
    let large_total = HEAP.large_count();
    assert!(large_total > 0);

    let mut saw_oom = false;
    for k in 1..=large_total {
        rt.interp.collect = Some(Vec::new());
        HEAP.fail_after(k);
        let res = rt.run(&stmts_60, "<collect-fail-after>");
        HEAP.fail_after(0);
        rt.interp.collect = None;
        match res {
            Ok(_) => {}
            Err(e) if e.kind == Kind::Memory => {
                saw_oom = true;
            }
            Err(e) => panic!("collect at fail_after={k} unexpected Err({e:?})"),
        }
        assert_eq!(rt.interp.frame_state_snapshot(), (0, 0, 0, 0, 0));
        assert_clean_recovery(&mut rt);
    }
    assert!(saw_oom, "collect never hit Kind::Memory across fail_after=1..={large_total}");

    rt.interp.collect = Some(Vec::new());
    HEAP.fail_every(1);
    let err = match rt.run(&stmts_60, "<collect-fail-every>") {
        Err(e) => e,
        Ok(_) => panic!("expected Kind::Memory from collect under fail_every(1)"),
    };
    HEAP.fail_every(0);
    rt.interp.collect = None;
    assert_eq!(err.kind, Kind::Memory);
    assert_eq!(rt.interp.frame_state_snapshot(), (0, 0, 0, 0, 0));
    assert_clean_recovery(&mut rt);
}

#[test]
fn qualified_511_symbol_alloc_failure_unwinds_cleanly_and_recovers() {
    let _guard = TestGuard::acquire();
    HEAP.fail_every(0);
    HEAP.fail_after(0);
    HEAP.set_limit(0, 0);

    // Direct Interner test: 511-byte (255 + 1 + 255) module-qualified symbols succeed normally
    // and report Kind::Memory cleanly without aborting when the arena reserve fails.
    let qual511 = format!("{}`{}", "s".repeat(255), "m".repeat(255));
    assert_eq!(qual511.len(), 511);

    let mut syms = Interner::try_new().expect("baseline Interner::try_new failed");
    let id = syms.intern(&qual511);
    assert!(syms.failure().is_none());
    assert_ne!(id, klong_core::sym::X);
    assert_eq!(syms.lookup(&qual511), Some(id));
    assert_eq!(syms.name(id), qual511);

    let mut oom_syms = Interner::try_new().expect("oom Interner::try_new failed");
    HEAP.fail_every(1);
    let bad = oom_syms.intern(&qual511);
    HEAP.fail_every(0);
    assert_eq!(bad, klong_core::sym::X);
    assert_eq!(oom_syms.failure().map(|e| e.kind), Some(Kind::Memory));
    assert_eq!(oom_syms.lookup(&qual511), None);

    // End-to-end Runtime test: fresh Runtime per fault so Interner bucket/arena cache is cold.
    let mod255 = "m".repeat(255);
    let expr = format!(
        ".module(:{}); {}::777; .module(0); {}",
        mod255,
        "s".repeat(255),
        "s".repeat(255)
    );
    let mut base_rt = Runtime::try_new(Board::default(), Config::default(), None)
        .expect("baseline Runtime::try_new failed");
    HEAP.reset_counters();
    let base = base_rt
        .run(&expr, "<qual511-base>")
        .expect("baseline qual511 failed")
        .expect("baseline qual511 returned None");
    assert_eq!(base.as_int(), Some(777));
    assert_eq!(base_rt.interp.frame_state_snapshot(), (0, 0, 0, 0, 0));
    let large_total = HEAP.large_count();
    assert!(large_total > 0, "qual511 should perform at least 1 large allocation");

    let mut saw_oom = false;
    for k in 1..=large_total {
        let mut rt = Runtime::try_new(Board::default(), Config::default(), None)
            .expect("Runtime::try_new failed before fail_after");
        HEAP.fail_after(k);
        let res = rt.run(&expr, "<qual511-fail-after>");
        HEAP.fail_after(0);
        match res {
            Ok(Some(v)) => assert_eq!(v.as_int(), Some(777), "unexpected value at k={k}"),
            Ok(other) => panic!("qual511 at k={k} unexpected Ok({:?})", other.map(|x| x.describe())),
            Err(e) => {
                assert_eq!(e.kind, Kind::Memory, "qual511 at k={k} got {e:?}");
                saw_oom = true;
            }
        }
        assert_eq!(rt.interp.frame_state_snapshot(), (0, 0, 0, 0, 0));
        assert_clean_recovery(&mut rt);
        assert_synced_module_recovery(&mut rt, &mod255);
    }
    assert!(saw_oom, "qual511 never hit Kind::Memory across fail_after=1..={large_total}");

    for stride in [1usize, 2, 3, 5] {
        let mut rt = Runtime::try_new(Board::default(), Config::default(), None)
            .expect("Runtime::try_new failed before fail_every");
        HEAP.fail_every(stride);
        let res = rt.run(&expr, "<qual511-fail-every>");
        HEAP.fail_every(0);
        match res {
            Ok(Some(v)) => assert_eq!(v.as_int(), Some(777), "unexpected value at stride={stride}"),
            Ok(other) => panic!("qual511 at stride={stride} unexpected Ok({:?})", other.map(|x| x.describe())),
            Err(e) => assert_eq!(e.kind, Kind::Memory, "qual511 at stride={stride} got {e:?}"),
        }
        assert_eq!(rt.interp.frame_state_snapshot(), (0, 0, 0, 0, 0));
        assert_clean_recovery(&mut rt);
        assert_synced_module_recovery(&mut rt, &mod255);
    }

    for headroom in [512usize, 1024] {
        let mut rt = Runtime::try_new(Board::default(), Config::default(), None)
            .expect("Runtime::try_new failed before tight limit");
        HEAP.set_limit(HEAP.used() + headroom, 256);
        let res = rt.run(&expr, "<qual511-limit>");
        HEAP.set_limit(0, 0);
        let err = match res {
            Err(e) => e,
            Ok(_) => panic!("expected Kind::Memory for qual511 under headroom={headroom}"),
        };
        assert_eq!(err.kind, Kind::Memory);
        assert_eq!(rt.interp.frame_state_snapshot(), (0, 0, 0, 0, 0));
        assert_clean_recovery(&mut rt);
        assert_synced_module_recovery(&mut rt, &mod255);
    }
}

#[test]
fn module_parse_failure_and_set_module_oom_roll_back_cleanly() {
    let _guard = TestGuard::acquire();
    HEAP.fail_every(0);
    HEAP.fail_after(0);
    HEAP.set_limit(0, 0);

    // 1. Syntax error after .module(:mymod) rolls back Interp::module.
    let mut rt = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    let err = match rt.run(".module(:mymod); {x", "<mod-syntax-err>") {
        Err(e) => e,
        Ok(_) => panic!("expected syntax error"),
    };
    assert_eq!(err.kind, Kind::Syntax);
    assert_plain_avg_recovery(&mut rt);

    // strict=2: `.module(:mymod); @@@` also fails at parse time and rolls back Interp::module.
    let mut rt_strict = Runtime::try_new(Board::default(), Config { strict: 2, ..Config::default() }, None).unwrap();
    let err = match rt_strict.run(".module(:mymod); @@@", "<mod-strict-err>") {
        Err(e) => e,
        Ok(_) => panic!("expected strict syntax error"),
    };
    assert_eq!(err.kind, Kind::Syntax);
    assert_plain_avg_recovery(&mut rt_strict);

    // 2. Prior module is restored on both parse and streamed-parse failure.
    rt.run(".module(:prev)", "<enter-prev>").unwrap();
    assert_eq!(rt.interp.current_module(), Some("prev"));
    let err = match rt.run(".module(:mymod); {x", "<mod-nested-err>") {
        Err(e) => e,
        Ok(_) => panic!("expected nested syntax error"),
    };
    assert_eq!(err.kind, Kind::Syntax);
    assert_eq!(rt.interp.current_module(), Some("prev"));
    let avg_prev = rt.run(":avg", "<avg-prev>").unwrap().unwrap();
    assert_eq!(rt.interp.format(&avg_prev), ":avg`prev");

    let err = match rt.run_streamed(".module(:mymod) + {x".into(), "<mod-stream-err>") {
        Err(e) => e,
        Ok(_) => panic!("expected streamed syntax error"),
    };
    assert_eq!(err.kind, Kind::Syntax);
    assert_eq!(rt.interp.current_module(), Some("prev"));

    // 3. set_module(Some("m"*255)) under OOM leaves both scopes and module consistent.
    // Pre-intern `mod255` and ensure `scopes` has spare capacity so the old ordering
    // (module_start before try_str) would have pushed Scope::Module before try_str failed.
    let mod255 = "m".repeat(255);
    let mut rt2 = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    rt2.interp.set_module(Some("warm")).unwrap();
    rt2.interp.set_module(None).unwrap();
    rt2.interp.syms.intern(&mod255);
    assert!(rt2.interp.syms.failure().is_none());
    for _ in 0..270 {
        HEAP.set_limit(HEAP.used() + 200, 0);
        let res = rt2.interp.set_module(Some(&mod255));
        HEAP.set_limit(0, 0);
        assert_eq!(res.unwrap_err().kind, Kind::Memory);
        assert_eq!(rt2.interp.current_module(), None);
    }
    let fresh_mod = "n".repeat(255);
    let mut rt3 = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    HEAP.set_limit(HEAP.used() + 200, 0);
    let res = rt3.interp.set_module(Some(&fresh_mod));
    HEAP.set_limit(0, 0);
    assert_eq!(res.unwrap_err().kind, Kind::Memory);
    assert_plain_avg_recovery(&mut rt3);

    // Disarmed set_module(Some(mod255)) still succeeds because no scopes were leaked.
    rt2.interp.set_module(Some(&mod255)).expect("set_module should succeed after OOM retries");
    assert_eq!(rt2.interp.current_module(), Some(mod255.as_str()));
    let avg_m = rt2.run(":avg", "<avg-m255>").unwrap().unwrap();
    assert_eq!(rt2.interp.format(&avg_m), format!(":avg`{mod255}"));
}

#[test]
fn module_eval_failure_keeps_module_and_scope_synced() {
    let _guard = TestGuard::acquire();
    HEAP.fail_every(0);
    HEAP.fail_after(0);
    HEAP.set_limit(0, 0);

    fn expect_err(res: Result<Option<klong_core::Value>, klong_core::Error>) -> klong_core::Error {
        match res {
            Err(e) => e,
            Ok(_) => panic!("expected Err, got Ok"),
        }
    }

    // 1. `[1]@5; .module(:mymod)` -> error, then module is None and `:avg` is `:avg`.
    let mut rt = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    assert_eq!(expect_err(rt.run("[1]@5; .module(:mymod)", "<eval-before-mod>")).kind, Kind::Range);
    assert_plain_avg_recovery(&mut rt);

    // `check_statement` error (`.extern("f";"int -> int"); .module(:mymod)`) -> module is None.
    assert_eq!(
        expect_err(rt.run(".extern(\"f\";\"int -> int\"); .module(:mymod)", "<extern-before-mod>")).kind,
        Kind::Type
    );
    assert_plain_avg_recovery(&mut rt);

    // `.E("[1]@5; .module(:mymod)")` -> error, then module is None and `:avg` is `:avg`.
    assert_eq!(expect_err(rt.run(".E(\"[1]@5; .module(:mymod)\")", "<dot-e-fail>")).kind, Kind::Range);
    assert_plain_avg_recovery(&mut rt);

    // 2. `.module(:a); secret::123; [1]@5; .module(0)` -> error, then module is Some("a") and `:avg` is `:avg`a`.
    let mut rt_a = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    assert_eq!(
        expect_err(rt_a.run(".module(:a); secret::123; [1]@5; .module(0)", "<mid-stop-fail>")).kind,
        Kind::Range
    );
    assert_eq!(rt_a.interp.current_module(), Some("a"));
    let avg_a = rt_a.run(":avg", "<avg-a>").unwrap().unwrap();
    assert_eq!(rt_a.interp.format(&avg_a), ":avg`a");
    assert_eq!(rt_a.run("secret", "<read-secret>").unwrap().unwrap().as_int(), Some(123));

    // 3. `.module(:a); avar::1; [1]@5; .module(:b)` -> error, then module is Some("a") and `:avg` is `:avg`a`.
    let mut rt_b = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    assert_eq!(
        expect_err(rt_b.run(".module(:a); avar::1; [1]@5; .module(:b)", "<mid-switch-fail>")).kind,
        Kind::Range
    );
    assert_eq!(rt_b.interp.current_module(), Some("a"));
    let avg_b = rt_b.run(":avg", "<avg-a2>").unwrap().unwrap();
    assert_eq!(rt_b.interp.format(&avg_b), ":avg`a");
    assert_eq!(rt_b.run("avar", "<read-avar>").unwrap().unwrap().as_int(), Some(1));

    // 4. `.l(...)` (load_prog) failure still rolls back both scopes and module cleanly.
    #[cfg(feature = "files")]
    {
        let mut board = Board::default();
        let f = board.fs.open("bad.kg", Mode::Write).unwrap();
        board.fs.write(f, b".module(:loaded)\nlvar::99\n[1]@5\n").unwrap();
        board.fs.close(f);
        let mut rt_load = Runtime::try_new(board, Config::default(), None).unwrap();
        rt_load.run(".module(:outer)", "<enter-outer>").unwrap();
        assert_eq!(expect_err(rt_load.run(".l(\"bad.kg\")", "<load-bad>")).kind, Kind::Range);
        assert_eq!(rt_load.interp.current_module(), Some("outer"));
        let avg_outer = rt_load.run(":avg", "<avg-outer>").unwrap().unwrap();
        assert_eq!(rt_load.interp.format(&avg_outer), ":avg`outer");
    }

    // 5. Eval-time `.module(:overflow)` failure at 32,767 scopes (`too many modules`) in both `run_parsed` and `run_streamed`.
    let mut rt_ovf = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    for _ in 0..16_383 {
        rt_ovf.interp.module_start("a").unwrap();
        rt_ovf.interp.module_stop().unwrap();
    }
    assert_eq!(rt_ovf.interp.current_module(), None);
    let err_p = expect_err(rt_ovf.run(".module(:overflow)", "<ovf-parsed>"));
    assert_eq!(err_p.kind, Kind::Range);
    assert!(err_p.message.contains("too many modules"), "got {err_p:?}");
    assert_plain_avg_recovery(&mut rt_ovf);

    let err_s = expect_err(rt_ovf.run_streamed(".module(:overflow)".into(), "<ovf-streamed>"));
    assert_eq!(err_s.kind, Kind::Range);
    assert!(err_s.message.contains("too many modules"), "got {err_s:?}");
    assert_plain_avg_recovery(&mut rt_ovf);

    // Also verify push_scope OOM on `.module(:oommod)` when in `:prev` keeps `:prev` in `run_streamed`.
    let mut rt_oom = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    for _ in 0..127 {
        rt_oom.interp.module_start("a").unwrap();
        rt_oom.interp.module_stop().unwrap();
    }
    rt_oom.run(".module(:prev)", "<prev>").unwrap();
    assert_eq!(rt_oom.interp.current_module(), Some("prev"));
    rt_oom.interp.syms.intern("oommod");
    HEAP.fail_every(1);
    let res_s = rt_oom.run_streamed(String::from(".module(:oommod)"), "<oom-stream>");
    HEAP.fail_every(0);
    assert_eq!(expect_err(res_s).kind, Kind::Memory);
    assert_eq!(rt_oom.interp.current_module(), Some("prev"));
    let avg_p = rt_oom.run(":avg", "<avg-prev-oom>").unwrap().unwrap();
    assert_eq!(rt_oom.interp.format(&avg_p), ":avg`prev");

    // 6. Ok-returning `.try`, false `:[0; ...]`, and uncalled `f::{...}` must keep `module` synced with `scopes`.
    let mut rt_ok = Runtime::try_new(Board::default(), Config::default(), None).unwrap();
    rt_ok.run(".try({[1]@5; .module(:mymod)}; [])", "<try-mod>").unwrap();
    assert_plain_avg_recovery(&mut rt_ok);
    rt_ok.run("foo::42", "<foo-plain>").unwrap();
    assert!(rt_ok.interp.global("foo").is_some() && rt_ok.interp.global("foo`mymod").is_none());

    assert_eq!(rt_ok.run(":[0; .module(:mymod); 1]", "<false-branch>").unwrap().unwrap().as_int(), Some(1));
    assert_plain_avg_recovery(&mut rt_ok);

    assert_eq!(rt_ok.run("f::{.module(:mymod)}; 1", "<uncalled-fn>").unwrap().unwrap().as_int(), Some(1));
    assert_plain_avg_recovery(&mut rt_ok);

    // Calling `f()` enters `:mymod`, and streamed multi-statement uncalled `g::{...}` + `x::1` stays plain.
    rt_ok.run("f()", "<call-f>").unwrap();
    assert_eq!(rt_ok.interp.current_module(), Some("mymod"));
    let avg_m = rt_ok.run(":avg", "<avg-mymod>").unwrap().unwrap();
    assert_eq!(rt_ok.interp.format(&avg_m), ":avg`mymod");
    rt_ok.run(".module(0)", "<exit-mymod>").unwrap();
    assert_plain_avg_recovery(&mut rt_ok);

    rt_ok.run_streamed(".try({[1]@5; .module(:mymod)}; [])\ng::{.module(:mymod)}; 1\nplains::9".into(), "<stream-ok>").unwrap();
    assert_plain_avg_recovery(&mut rt_ok);
    assert!(rt_ok.interp.global("plains").is_some() && rt_ok.interp.global("plains`mymod").is_none());

    // `.module(:outer); .try({[1]@5; .module(0)}; [])` preserves `:outer`.
    rt_ok.run(".module(:outer)", "<enter-outer>").unwrap();
    rt_ok.run(".try({[1]@5; .module(0)}; [])", "<try-stop>").unwrap();
    assert_eq!(rt_ok.interp.current_module(), Some("outer"));
    let avg_o = rt_ok.run(":avg", "<avg-outer-try>").unwrap().unwrap();
    assert_eq!(rt_ok.interp.format(&avg_o), ":avg`outer");

    // `.try({.module(:overflow)}; [])` at 32,767 scopes keeps Plain (`None`) in both `run` and `run_streamed`.
    rt_ovf.run(".try({.module(:overflow)}; [])", "<try-ovf-parsed>").unwrap();
    assert_plain_avg_recovery(&mut rt_ovf);
    rt_ovf.run_streamed(".try({.module(:overflow)}; [])".into(), "<try-ovf-stream>").unwrap();
    assert_plain_avg_recovery(&mut rt_ovf);

    // 7. File modules (`export::...` with `cur_mod != 0`) isolate unexecuted/caught `.module(...)` and `.E(...)`.
    #[cfg(feature = "files")]
    {
    let mut fmod_board = Board::default();
    let f1 = fmod_board.fs.open("realfmod.kg", Mode::Write).unwrap();
    fmod_board.fs.write(
        f1,
        concat!(
            "export:::{;\"ok\";1}\n",
            ":[0; .module(:bogus1); 1]\n",
            "s1:::avg\n",
            ".try({[1]@5; .module(:bogus2)}; [])\n",
            "s2:::avg\n",
            "f::{.module(:bogus3)}; 1\n",
            "s3:::avg\n",
            "e1::.E(\":avg\")\n",
            ".E(\"eleak::99\")\n",
            ".module(:good)\n",
            "s4:::avg\n",
            ":[0; .module(:bogus4); 1]\n",
            "s5:::avg\n",
            ".try({[1]@5; .module(:bogus5)}; [])\n",
            "s6:::avg\n",
            "e2::.E(\":avg\")\n",
            ".module(0)\n",
            "s7:::avg\n",
            "export:::{;\"s1\";s1;\"s2\";s2;\"s3\";s3;\"s4\";s4;\"s5\";s5;\"s6\";s6;\"s7\";s7;\"e1\";e1;\"e2\";e2}\n",
        )
        .as_bytes(),
    ).unwrap();
    fmod_board.fs.close(f1);

    let f2 = fmod_board.fs.open("classic_bad.kg", Mode::Write).unwrap();
    fmod_board.fs.write(f2, b".module(:badload)\n[1]@5\n").unwrap();
    fmod_board.fs.close(f2);

    let f3 = fmod_board.fs.open("goodfmod.kg", Mode::Write).unwrap();
    fmod_board.fs.write(
        f3,
        concat!(
            ".module(:good)\n",
            ".try({.l(\"classic_bad.kg\")}; [])\n",
            "afterload:::avg\n",
            "eouter::.E(\":avg\")\n",
            ".E(\"eleakouter::77\")\n",
            ".module(0)\n",
            "export:::{;\"afterload\";afterload;\"eouter\";eouter}\n",
        )
        .as_bytes(),
    ).unwrap();
    fmod_board.fs.close(f3);

    let mut rt_fmod = Runtime::try_new(fmod_board, Config::default(), None).unwrap();
    rt_fmod.run(".l(\"realfmod.kg\")", "<load-realfmod-plain>").unwrap();
    assert_plain_avg_recovery(&mut rt_fmod);
    for (key, expected) in [
        ("s1", ":avg"),
        ("s2", ":avg"),
        ("s3", ":avg"),
        ("e1", ":avg"),
        ("s4", ":avg`good"),
        ("s5", ":avg`good"),
        ("s6", ":avg`good"),
        ("e2", ":avg"),
        ("s7", ":avg"),
    ] {
        let val = rt_fmod.run(&format!("realfmod.{key}"), "<check-realfmod>").unwrap().unwrap();
        assert_eq!(rt_fmod.interp.format(&val), expected, "realfmod.{key}");
    }
    assert_eq!(rt_fmod.interp.global("eleak").and_then(|v| v.as_int()), Some(99));
    assert!(rt_fmod.interp.global("eleak`bogus3").is_none());

    // Load `goodfmod.kg` inside `.module(:outer)`: `:good` persists across failed classic `.l`, and `.E` sees `:outer`.
    rt_fmod.run(".module(:outer)", "<enter-outer-fmod>").unwrap();
    rt_fmod.run("gf::.l(\"goodfmod.kg\")", "<load-goodfmod-outer>").unwrap();
    assert_eq!(rt_fmod.interp.current_module(), Some("outer"));
    let avg_outer2 = rt_fmod.run(":avg", "<avg-outer-after>").unwrap().unwrap();
    assert_eq!(rt_fmod.interp.format(&avg_outer2), ":avg`outer");
    let afterload = rt_fmod.run("gf.afterload", "<check-afterload>").unwrap().unwrap();
    assert_eq!(rt_fmod.interp.format(&afterload), ":avg`good");
    let eouter = rt_fmod.run("gf.eouter", "<check-eouter>").unwrap().unwrap();
    assert_eq!(rt_fmod.interp.format(&eouter), ":avg`outer");
    assert_eq!(rt_fmod.interp.global("eleakouter`outer").and_then(|v| v.as_int()), Some(77));
    assert!(rt_fmod.interp.global("eleakouter`good").is_none());

    // OOM on `.module(:oommod)` inside a file module (`cur_mod != 0`) keeps `mod_classic` / `current_module` synced.
    let mid = rt_fmod.interp.module_new("oomfmod.kg", "", false).unwrap();
    HEAP.fail_every(1);
    let oom_fmod = rt_fmod.interp.module_run(mid, String::from(".module(:oommod)"), "oomfmod.kg");
    HEAP.fail_every(0);
    assert_eq!(expect_err(oom_fmod).kind, Kind::Memory);
    rt_fmod.interp.module_drop(mid);
    assert_eq!(rt_fmod.interp.current_module(), Some("outer"));
    let avg_outer3 = rt_fmod.run(":avg", "<avg-outer-oom>").unwrap().unwrap();
    assert_eq!(rt_fmod.interp.format(&avg_outer3), ":avg`outer");

    // 8. Indirect `f()`/`g()` inside a file module (`cur_mod != 0`) and cross-module `ef.fnMod()`/`ef.fnModE()`/`ef.fnModErr()`.
    let mut xm_board = Board::default();
    let xf1 = xm_board.fs.open("fcall_mod.kg", Mode::Write).unwrap();
    xm_board.fs.write(
        xf1,
        concat!(
            "export:::{;\"ok\";1}\n",
            "f::{.module(:a)}; 1\n",
            "f()\n",
            "s1:::avg\n",
            "g::{.module(0)}; 1\n",
            "g()\n",
            "s2:::avg\n",
            ".module(:good)\n",
            "s3:::avg\n",
            "g()\n",
            "s4:::avg\n",
            "export:::{;\"s1\";s1;\"s2\";s2;\"s3\";s3;\"s4\";s4}\n",
        )
        .as_bytes(),
    ).unwrap();
    xm_board.fs.close(xf1);

    let xf2 = xm_board.fs.open("expfmod.kg", Mode::Write).unwrap();
    xm_board.fs.write(
        xf2,
        concat!(
            "fnMod::{.module(:bogusrt); :avg}\n",
            "fnModErr::{.module(:boguserr); [1]@5}\n",
            "fnModE::{.module(:boguse); .E(\"1\"); :avg}\n",
            ".module(0)\n",
            "export:::{;\"fnMod\";fnMod;\"fnModErr\";fnModErr;\"fnModE\";fnModE}\n",
        )
        .as_bytes(),
    ).unwrap();
    xm_board.fs.close(xf2);

    let xf3 = xm_board.fs.open("callerfmod.kg", Mode::Write).unwrap();
    xm_board.fs.write(
        xf3,
        concat!(
            ".l(\"expfmod.kg\";:ef)\n",
            ".module(:good2)\n",
            "a1:::avg\n",
            "ef.fnMod()\n",
            ":[0; .module(:unused1); 1]\n",
            "a2:::avg\n",
            ".try({ef.fnModErr()}; [])\n",
            ":[0; .module(:unused2); 1]\n",
            "a3:::avg\n",
            "ef.fnModE()\n",
            ":[0; .module(:unused3); 1]\n",
            "a4:::avg\n",
            ".module(0)\n",
            "export:::{;\"a1\";a1;\"a2\";a2;\"a3\";a3;\"a4\";a4}\n",
        )
        .as_bytes(),
    ).unwrap();
    xm_board.fs.close(xf3);

    let mut rt_xm = Runtime::try_new(xm_board, Config::default(), None).unwrap();
    rt_xm.run(".l(\"fcall_mod.kg\";:fc)", "<load-fcall-mod>").unwrap();
    assert_plain_avg_recovery(&mut rt_xm);
    for (k, exp) in [("s1", ":avg`a"), ("s2", ":avg"), ("s3", ":avg`good"), ("s4", ":avg")] {
        let v = rt_xm.run(&format!("fc.{k}"), "<check-fc>").unwrap().unwrap();
        assert_eq!(rt_xm.interp.format(&v), exp, "fc.{k}");
    }

    rt_xm.run(".l(\"expfmod.kg\";:ef)", "<load-expfmod>").unwrap();
    rt_xm.run("ef.fnModE()", "<ef-mode-plain>").unwrap();
    assert_plain_avg_recovery(&mut rt_xm);
    rt_xm.run("eleak::777", "<eleak-plain>").unwrap();
    assert_eq!(rt_xm.interp.global("eleak").and_then(|v| v.as_int()), Some(777));
    assert!(rt_xm.interp.global("eleak`boguse").is_none());

    rt_xm.run("ef.fnMod()", "<ef-mod-plain>").unwrap();
    rt_xm.run(".try({ef.fnModErr()}; [])", "<ef-moderr-plain>").unwrap();
    assert_plain_avg_recovery(&mut rt_xm);

    rt_xm.run(".l(\"callerfmod.kg\";:cf)", "<load-callerfmod>").unwrap();
    assert_plain_avg_recovery(&mut rt_xm);
    for k in ["a1", "a2", "a3", "a4"] {
        let v = rt_xm.run(&format!("cf.{k}"), "<check-cf>").unwrap().unwrap();
        assert_eq!(rt_xm.interp.format(&v), ":avg`good2", "cf.{k}");
    }
    }
}
