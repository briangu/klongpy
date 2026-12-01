//! Stateful WebAssembly evaluator for the `klongpy.org` browser playground.
//!
//! Uses `Counting<std::alloc::System>` (`dlmalloc` on `wasm32-unknown-unknown`) so memory is
//! freed across evaluations and `.mem()` reports live heap usage, peak, and limit.
use std::alloc::{alloc, dealloc, Layout, System};
use std::cell::RefCell;
use std::rc::Rc;

use klong_core::Config;
use klong_rt::heap::Counting;
use klong_rt::memfs::MemFs;
use klong_rt::{FileSystem, Platform, Runtime};

#[global_allocator]
static HEAP: Counting<System> = Counting::new(System);

const DEFAULT_STACK_BYTES: usize = 256 * 1024;
const DEFAULT_HEAP_LIMIT: usize = 64 * 1024 * 1024;
const RESERVE: usize = 16 * 1024;

fn mem_stats() -> (usize, usize, usize) {
    (HEAP.used(), HEAP.peak(), HEAP.limit())
}

fn mem_pressed() -> bool {
    HEAP.pressed()
}

#[cfg(target_arch = "wasm32")]
extern "C" {
    fn host_now_ms() -> f64;
    fn host_perf_us() -> f64;
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn host_now_ms() -> f64 {
    0.0
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn host_perf_us() -> f64 {
    0.0
}

struct WasmPlatform {
    fs: MemFs,
    stdout: Rc<RefCell<Vec<u8>>>,
}

impl Platform for WasmPlatform {
    fn name(&self) -> &str {
        "wasm"
    }

    fn now_us(&self) -> u64 {
        // SAFETY: host import returns current monotonic time in microseconds.
        let us = unsafe { host_perf_us() };
        if us > 0.0 {
            us as u64
        } else {
            0
        }
    }

    fn wall_clock(&self) -> Option<f64> {
        // SAFETY: host import returns Unix epoch milliseconds.
        let ms = unsafe { host_now_ms() };
        if ms > 0.0 {
            Some(ms / 1000.0)
        } else {
            None
        }
    }

    fn wall_clock_ns(&self) -> Option<i64> {
        // SAFETY: host import returns Unix epoch milliseconds.
        let ms = unsafe { host_now_ms() };
        if ms > 0.0 {
            Some((ms * 1_000_000.0) as i64)
        } else {
            None
        }
    }

    fn idle(&mut self) {}

    fn console_read(&mut self, _: &mut [u8]) -> usize {
        0
    }

    fn console_write(&mut self, bytes: &[u8]) {
        if let Ok(mut buf) = self.stdout.try_borrow_mut() {
            if buf.try_reserve(bytes.len()).is_ok() {
                buf.extend_from_slice(bytes);
            }
        }
    }

    fn fs(&mut self) -> Option<&mut dyn FileSystem> {
        Some(&mut self.fs)
    }
}

struct Session {
    rt: Runtime<WasmPlatform>,
    stdout: Rc<RefCell<Vec<u8>>>,
    result: Vec<u8>,
    stack_bytes: usize,
    heap_limit: usize,
}

impl Session {
    fn new(stack_bytes: usize, heap_limit: usize) -> Session {
        let reserve = if heap_limit > 0 { RESERVE } else { 0 };
        HEAP.set_limit(heap_limit, reserve);
        let mut cfg = if stack_bytes == 0 {
            Config::default()
        } else {
            Config::for_stack(stack_bytes)
        };
        if heap_limit > 0 {
            cfg.mem_probe = Some(mem_pressed);
        }
        let stdout = Rc::new(RefCell::new(Vec::new()));
        let platform = WasmPlatform {
            fs: MemFs::new(),
            stdout: stdout.clone(),
        };
        let rt = Runtime::new(platform, cfg, Some(mem_stats));
        Session {
            rt,
            stdout,
            result: Vec::new(),
            stack_bytes,
            heap_limit,
        }
    }
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

fn ensure_session<R>(f: impl FnOnce(&mut Session) -> R) -> R {
    SESSION.with(|cell| {
        let mut opt = cell.borrow_mut();
        let sess = opt.get_or_insert_with(|| Session::new(DEFAULT_STACK_BYTES, DEFAULT_HEAP_LIMIT));
        f(sess)
    })
}

/// Initialize (or re-initialize) the persistent Klong WASM session.
/// Pass `0` for `stack_bytes` to use `Config::default()`, and `0` for `heap_limit` for unlimited heap.
#[no_mangle]
pub extern "C" fn kg_init(stack_bytes: usize, heap_limit: usize) {
    SESSION.with(|cell| {
        // Drop previous runtime before resetting peak so freed allocations are reflected.
        *cell.borrow_mut() = None;
        HEAP.reset_peak();
        *cell.borrow_mut() = Some(Session::new(stack_bytes, heap_limit));
    });
}

/// Reset the persistent session, freeing all Klong definitions and restoring configured limits.
#[no_mangle]
pub extern "C" fn kg_reset() {
    let (stack_bytes, heap_limit) = SESSION.with(|cell| {
        let mut opt = cell.borrow_mut();
        let dims = opt
            .as_ref()
            .map(|s| (s.stack_bytes, s.heap_limit))
            .unwrap_or((DEFAULT_STACK_BYTES, DEFAULT_HEAP_LIMIT));
        *opt = None;
        dims
    });
    HEAP.reset_peak();
    SESSION.with(|cell| {
        *cell.borrow_mut() = Some(Session::new(stack_bytes, heap_limit));
    });
}

/// Allocate `len` bytes in WASM linear memory for host input buffers.
#[no_mangle]
pub extern "C" fn kg_alloc(len: usize) -> *mut u8 {
    let size = len.max(1);
    let Ok(layout) = Layout::from_size_align(size, 1) else {
        return core::ptr::null_mut();
    };
    // SAFETY: `size >= 1`, alignment 1 is valid.
    unsafe { alloc(layout) }
}

/// Free a buffer previously returned by `kg_alloc`.
///
/// # Safety
/// `ptr` must have been allocated by `kg_alloc(len)` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn kg_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let size = len.max(1);
    if let Ok(layout) = Layout::from_size_align(size, 1) {
        // SAFETY: caller contract matches `kg_alloc`.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Evaluate UTF-8 Klong source at `(ptr, len)` inside the persistent session.
/// Returns `0` on success, `1` on Klong error (formatted in result buffer), `2` on invalid UTF-8.
///
/// # Safety
/// `(ptr, len)` must point to readable memory of `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn kg_eval(ptr: *const u8, len: usize) -> i32 {
    let bytes = if len == 0 {
        &[]
    } else if ptr.is_null() {
        return 2;
    } else {
        // SAFETY: caller contract.
        unsafe { core::slice::from_raw_parts(ptr, len) }
    };
    let text = match core::str::from_utf8(bytes) {
        Ok(t) => t.to_string(),
        Err(_) => {
            ensure_session(|sess| {
                sess.stdout.borrow_mut().clear();
                sess.result = b"invalid UTF-8 input".to_vec();
            });
            return 2;
        }
    };
    ensure_session(|sess| {
        sess.stdout.borrow_mut().clear();
        sess.result.clear();
        let (out, code) = match sess.rt.run(&text, "<playground>") {
            Ok(Some(v)) => match sess.rt.interp.format(&v) {
                s => (s.into_bytes(), 0),
            },
            Ok(None) => (Vec::new(), 0),
            Err(e) => (e.render().into_bytes(), 1),
        };
        sess.result = out;
        code
    })
}

/// Write a file into the in-memory `MemFs` (e.g., sample datasets for `.l` or CSV/file demos).
/// Returns `0` on success, `1` on error.
///
/// # Safety
/// `(path_ptr, path_len)` and `(data_ptr, data_len)` must point to readable memory.
#[no_mangle]
pub unsafe extern "C" fn kg_set_file(
    path_ptr: *const u8,
    path_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    if path_ptr.is_null() || path_len == 0 {
        return 1;
    }
    // SAFETY: caller contract.
    let path_bytes = unsafe { core::slice::from_raw_parts(path_ptr, path_len) };
    let Ok(path) = core::str::from_utf8(path_bytes) else {
        return 1;
    };
    let data = if data_len == 0 || data_ptr.is_null() {
        &[]
    } else {
        // SAFETY: caller contract.
        unsafe { core::slice::from_raw_parts(data_ptr, data_len) }
    };
    ensure_session(|sess| {
        match sess.rt.shared.platform.borrow_mut().fs.put(path, data) {
            Ok(()) => 0,
            Err(_) => 1,
        }
    })
}

#[no_mangle]
pub extern "C" fn kg_result_ptr() -> *const u8 {
    ensure_session(|sess| sess.result.as_ptr())
}

#[no_mangle]
pub extern "C" fn kg_result_len() -> usize {
    ensure_session(|sess| sess.result.len())
}

#[no_mangle]
pub extern "C" fn kg_stdout_ptr() -> *const u8 {
    ensure_session(|sess| sess.stdout.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn kg_stdout_len() -> usize {
    ensure_session(|sess| sess.stdout.borrow().len())
}

#[no_mangle]
pub extern "C" fn kg_mem_used() -> usize {
    HEAP.used()
}

#[no_mangle]
pub extern "C" fn kg_mem_peak() -> usize {
    HEAP.peak()
}

#[no_mangle]
pub extern "C" fn kg_mem_limit() -> usize {
    HEAP.limit()
}
