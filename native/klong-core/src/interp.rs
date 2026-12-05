//! The evaluator: a recursive tree walk, right to left.
//!
//! Calling follows KlongPy (`_eval_fn`, `_resolve_fn`, `apply`, `_run_fn` in
//! `klongpy/interpreter.py`), because the conformance suite pins its consequences:
//!
//! * scope is dynamic: a function sees the locals of its callers (`functions.local-in-nested-call`);
//! * a function value is a piece of the tree, and a projection keeps its argument expressions
//!   unevaluated until the call is complete;
//! * a call with fewer arguments than the function takes is itself the value.
//!
//! Depth, interrupts and memory: every nested evaluation counts against `Config::max_depth`
//! (a `range` error, never a native stack overflow); every call and every adverb iteration
//! ticks, and every 4096 ticks the embedder's [`Hooks::tick`] runs.
#[macro_use]
mod body_call;
#[macro_use]
mod expression;
#[cfg(kani)]
mod eval_result_proofs;
#[cfg(kani)]
mod exact_field_binding_proofs;
#[cfg(all(test, feature = "host", feature = "speed"))]
mod leaf_operand_proofs;
mod chain_call;
mod function_runner;
mod written_call;
mod local_scope;
mod module_refs;
mod native_call;
#[cfg(feature = "speed")]
#[macro_use]
mod operand_leaf;
#[macro_use]
mod ready_apply;
#[macro_use]
mod resident_resolve;
mod resolver;
#[cfg(kani)]
mod step_sequence_proofs;

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::adverbs::dispatch as adverb_dispatch;
use crate::error::{Error, Kind, Result};
use crate::ops;
use crate::parse::{self, Parsed};
use crate::sym::{self, Interner, SymId, NO_SYMBOL as NO_LINK};
use crate::tree::{Node, NodeId, Range, Tree, NONE};
use crate::value::{try_push, try_vec, CallbackScope, Dict, Func, NativeFn, Slot, Value, WILDCARD};

use local_scope::FrameRef;

/// What the embedder gives the core. `tick` is called every 4096 calls or adverb iterations;
/// returning true interrupts the evaluation (Ctrl-C on a console).
pub trait Hooks {
    fn tick(&mut self) -> bool;
}

pub struct NoHooks;
impl Hooks for NoHooks {
    fn tick(&mut self) -> bool {
        false
    }
}

pub struct Config {
    /// Limit of nested evaluations: one per nested expression, so one to three per Klong call
    /// (the call, a conditional around it, an operator around that). The embedder must give the
    /// evaluating thread enough native stack for it: about 1 KiB per level in a release build
    /// on a 64-bit host (measured), several times that in a debug build.
    pub max_depth: u32,
    /// Strict level 0 to 2 (`docs/errors.md`).
    pub strict: u8,
    /// Stop with an `interrupt` error after this many ticks (fuzzing, tests).
    pub step_limit: Option<u64>,
    /// The slow tick (the platform's `idle`, Ctrl-C, the lane) runs when `ticks & tick_mask == 0`: every
    /// 4096 calls and adverb iterations by default. A slow processor lowers it: a Cortex-M0+ takes about
    /// 90 us for a call of a Klong function, so 4096 of them are 0.4 s without a look at the lane.
    pub tick_mask: u32,
    /// Set from outside (an interrupt handler) to stop the evaluation. Must live in memory
    /// where atomics work (internal RAM on the chips of `docs/native/porting.md`).
    pub interrupt: Option<&'static AtomicBool>,
    /// True when the allocator has passed its soft limit and is living on the reserve: the
    /// evaluation unwinds with a `memory` error at the next tick.
    pub mem_probe: Option<fn() -> bool>,
    /// Bytes of native stack the evaluator and the parser may use, measured from where the
    /// outermost `run` was entered. An evaluation or a parse that would go deeper ends with a
    /// `range` error, like `max_depth`, whatever a level costs on the target (the limit is
    /// checked against the real stack pointer). `None`: only `max_depth` bounds the recursion.
    /// See [`Config::for_stack`].
    pub stack_limit: Option<usize>,
    /// How deep data may nest (lists in lists, projections in projections): the constructors
    /// refuse to build anything deeper, because every walk over data recurses once per level.
    pub max_nest: u32,
}

/// Native stack one level of data nesting costs in the deepest walk (printing, matching, the
/// atomic pairing, drop): about 300 bytes on a 64-bit host in a release build,
/// with a margin.
pub const STACK_PER_NEST: usize = 384;

impl Default for Config {
    fn default() -> Config {
        Config { max_depth: 512, strict: 0, step_limit: None, tick_mask: 4095, interrupt: None, mem_probe: None, stack_limit: None, max_nest: crate::value::DEFAULT_MAX_NEST }
    }
}

impl Config {
    /// Limits for a task whose native stack is `bytes` large: a quarter of it (at least
    /// 2 KiB) is kept for what runs at the bottom of the recursion (an operator walking
    /// nested data, a system function, the platform), the rest is the evaluator's, and data
    /// nesting is capped so that a walk fits in half of what is kept.
    pub fn for_stack(bytes: usize) -> Config {
        Config::for_stack_keep(bytes, 0)
    }

    /// `for_stack` with the part kept for the bottom of the recursion given (0: a quarter). A board that knows
    /// what runs there (the lane's pump, a walk over nested data) can keep less and give the evaluator more.
    pub fn for_stack_keep(bytes: usize, keep: usize) -> Config {
        let keep = if keep == 0 { bytes / 4 } else { keep };
        let keep = keep.max(2048).min(bytes / 2);
        let nest = ((keep / 2) / STACK_PER_NEST).clamp(8, crate::value::DEFAULT_MAX_NEST as usize) as u32;
        Config { stack_limit: Some(bytes - keep), max_nest: nest, max_depth: u32::MAX, ..Config::default() }
    }
}

/// The address of something on the stack of the caller, as a number.
#[inline(always)]
pub(crate) fn stack_here() -> usize {
    let marker = 0u8;
    core::hint::black_box(&marker) as *const u8 as usize
}

/// A module scope made by `.l` (design point 1): the globals of one file. A function of the file runs in it (`Tree::module`).
#[derive(Default)]
struct ModScope {
    /// Sorted by symbol.
    vars: Vec<(SymId, Value)>,
    /// Weak handles to projections made in this module. A returned
    /// projection can contain an anonymous callee no variable holds.
    projections: Vec<alloc::rc::Weak<Func>>,
    /// The dictionary `.export` fixed.
    export: Option<Value>,
    /// A classic `.module` block set a qualified name here: a plain name that is not found is looked for among them.
    classic: bool,
    /// What the runtime tells of the file the module came from (cache key and directory, empty once the module is let go), whether it
    /// is a file of the image's library, and whether its body has finished.
    key: String,
    dir: String,
    lib: bool,
    done: bool,
}

/// One global scope (KlongPy's context list): the program's own names, or a module.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Plain,
    Module(SymId),
}

const JOURNALED: u16 = 0x8000;

/// One list of arguments on its way to a function: the arguments of a call or of a
/// projection (expressions of a tree, `NONE` for a hole), or values that are already
/// evaluated.
enum Layer {
    None,
    Tree(Rc<Tree>, Range),
    Vals(Vec<Value>),
    Slots(Vec<Slot>),
}

#[derive(Clone)]
enum Arg {
    Code(Rc<Tree>, NodeId),
    Val(Value),
}

/// Give back the room a table has beyond its elements, through a resize that the allocator may turn into a move: a table that grew
/// while memory was full lies where the memory was free, and what was freed above it since is better for it and for whatever
/// needs the room below (the board's allocator moves a small block up when there is a place higher: `kh_grow`).
fn compact<T>(v: &mut Vec<T>) {
    if v.try_reserve_exact(1).is_ok() {
        v.shrink_to_fit();
    }
}

/// A program to run: borrowed (copied once, for error messages) or handed over (kept as that copy).
/// A function literal of at least this many bytes of text, in a loaded program, is kept as text.
const LAZY_MIN: u32 = 24;
/// How many parsed functions kept as text are kept, and about how many bytes of trees they may hold between programs.
const LAZY_ENTRIES: usize = 24;
const LAZY_BUDGET: usize = 12288;

enum Prog<'a> {
    Text(&'a str),
    Owned(String),
    /// A text that lives as long as the program does (a library in the image): read in place, never copied.
    Static(&'static str),
}

pub struct Interp {
    pub syms: Interner,
    evaluation_state: crate::value::EvaluationState,
    pub cfg: Config,
    /// Native dot implementation for equal-length, nonempty packed float vectors.
    #[cfg(feature = "speed")]
    pub dot_kernel: fn(&[crate::Flt], &[crate::Flt]) -> crate::Flt,
    /// SPIKE: when set, the value of every statement of the program run at the top level is kept here (KlongPy's `exec`).
    pub collect: Option<Vec<Value>>,
    /// HOST (feature `host`): the embedder's implementation of the operators the core does not have (the gradient operators): called
    /// with the operator's glyph and its operands.
    #[cfg(feature = "host")]
    pub host_op: Option<Rc<HostOp>>,
    /// Optional numeric backend, invoked before evaluating dyads or the direct plus reduction.
    #[cfg(feature = "host")]
    pub host_numeric: Option<Rc<HostNumeric>>,
    /// HOST: called when the program run at the top level has been parsed and before its first statement runs (its warnings are
    /// then in `take_warnings`); an error from it ends the run with that error and nothing has run.
    #[cfg(feature = "host")]
    pub on_parsed: Option<Rc<dyn Fn(&mut Interp) -> Result<()>>>,
    /// HOST: the embedder takes over a numeric vector a primitive or a literal has produced (a torch backend wants its arrays on its
    /// device): called on every value `eval` returns that is a native vector; `None` leaves it as it is.
    #[cfg(feature = "host")]
    adopt: Option<Rc<dyn Fn(&mut Interp, &Value) -> Option<Value>>>,
    /// HOST: float atoms are computed and held as float32 (the host's arrays are float32, a torch backend): every float value `eval`
    /// returns is rounded to float32 (`set_float_width`). Off by default.
    #[cfg(feature = "host")]
    f32_floats: bool,
    /// Typed IPC calls may forward existing scalar values at full wire precision.
    #[cfg(feature = "host")]
    ipc_float_reads: bool,
    /// HOST: `adopt` is set or `f32_floats` is on: what `eval` has to look at in a value it returns (one test, as when there was only `adopt`).
    #[cfg(feature = "host")]
    post: bool,
    /// HOST: the arguments beyond the third of the call of a system function that is being made (set just before it runs).
    #[cfg(feature = "wide-args")]
    pub extra_args: Vec<Value>,
    /// KGPY-ONLY: says whether a system function is one the Python-hosted command has and this program does not (`klong-cli`: `kgpy_only.rs`).
    #[cfg(feature = "kgpy-only")]
    pub kgpy_only: Option<fn(&str) -> bool>,
    globals: Vec<Option<Value>>,
    /// Per global: the scope it was created in (and the `JOURNALED` bit).
    gscope: Vec<u16>,
    /// The global scopes, oldest first. `.module(:m)` adds a module scope and `.module(0)` a
    /// plain one, as KlongPy pushes a context for each.
    scopes: Vec<Scope>,
    /// Names a module scope holds: (plain name, scope, qualified name), in creation order.
    exports: Vec<(SymId, u16, SymId)>,
    /// Per symbol: (generation, the symbol whose global a read of it yields). Only used once
    /// there is a module.
    link: Vec<Cell<(u32, u32)>>,
    generation: u32,
    /// The global bindings a load has replaced, for undoing a load that fails.
    journal: Option<Journal>,
    /// Stack address where the outermost `run` was entered, and how many runs are nested.
    stack_base: usize,
    running: u32,
    /// A system function answered "no value" (KlongPy's None): see `no_value`.
    void: bool,
    /// High-water mark of native stack used below `stack_base`, in bytes.
    pub max_stack_seen: usize,
    /// The bindings of every running function in one array (a call claims the entries after the last, and gives them back when it returns:
    /// no allocation per call). Past the end of the last frame there can be arguments on their way to a call, see `arg`.
    slots: Vec<(SymId, Option<Value>)>,
    frames: Vec<FrameRef>,
    /// The first frame a name is looked for in by the code that is running: when it is the body of a function with named parameters
    /// (`f(a;b)::{...}`), the frame of that function, which sees its own locals and then the globals of its module and never the locals
    /// of whatever called it. Classic calls inherit this boundary. A callback with a live author
    /// frame can resume the boundary in which it was created.
    lex_base: usize,
    /// The module scope each frame belongs to (parallel to `frames`): a function sees the frames of its own module only.
    fmods: Vec<u16>,
    /// The module scope that is running (0: the program's own).
    cur_mod: u16,
    /// The scopes made by `.l`, by id minus one.
    modules: Vec<ModScope>,
    /// Module ids start after this many (the ids of modules that were all let go are not used again).
    mod_base: u16,
    /// Per symbol: how many bindings of it are on the frame stack.
    shadow: Vec<u32>,
    hooks: Box<dyn Hooks>,
    depth: u32,
    ticks: u64,
    frame_seq: u64,
    /// The function values made for a few tree nodes lately (a function literal's body is made into one at every
    /// call: an allocation). Each entry keeps its tree alive, so a tree's address cannot be taken for another's.
    lazy_cache: core::cell::RefCell<Vec<(usize, u32, Rc<Tree>, NodeId, usize)>>,
    /// How many functions kept as text were parsed again, how many bytes of trees (about) they were, and how many were let go to make room.
    lazy_stats: core::cell::Cell<(u64, u64, u64)>,
    body_cache: core::cell::RefCell<[Option<(usize, NodeId, Value)>; 8]>,
    body_next: Cell<u8>,
    layer_pool: Vec<Vec<Layer>>,
    module: Option<String>,
    /// Executed classic `.module(...)` name while running inside a file module (`cur_mod != 0`).
    mod_classic: Option<String>,
    /// High-water mark of `depth` (for sizing a board's stack).
    pub max_depth_seen: u32,
    /// Set when `register` or `set_global` encounters OOM during startup.
    startup_oom: bool,
}

/// An operator the embedder implements (see `Interp::host_op`).
#[cfg(feature = "host")]
pub type HostOp = dyn Fn(&mut Interp, &str, &[Value]) -> Result<Value>;

#[cfg(feature = "host")]
pub type HostNumeric = dyn Fn(&str, &Value, Option<&Value>) -> Option<Result<Value>>;

struct Journal {
    old: Vec<(SymId, Option<Value>)>,
    scopes: usize,
    exports: usize,
    module: Option<String>,
    mod_classic: Option<String>,
}

// One multi-name assignment records just the destinations it changes. Keeping the
// old values also preserves shared dictionary identity when a later target fails.
enum PriorBinding {
    Slot(usize, Option<Value>),
    AddedSlot(usize, SymId),
    Global(SymId, Option<Value>, u16),
    Module(usize, SymId, Option<Value>, bool),
    Field(Rc<core::cell::RefCell<Dict>>, Value, Option<Value>),
}

struct BindingBatch {
    prior: Vec<PriorBinding>,
    host: Vec<(Value, Value, Value)>,
}

pub(crate) struct Chain<'a> {
    pub tree: &'a Rc<Tree>,
    pub verb: NodeId,
    pub verb_arity: u8,
    pub verb_val: Value,
    /// The body of the verb when it is a function literal that `apply_fast` runs (found once for the whole chain).
    #[cfg(feature = "speed")]
    pub body: Option<Value>,
    pub advs: &'a [u32],
    pub first_arity: u8,
}

impl Interp {
    pub fn new(cfg: Config, hooks: Box<dyn Hooks>) -> Interp {
        let mut ip = Interp {
            syms: Interner::new(),
            evaluation_state: crate::value::EvaluationState::new(cfg.max_nest),
            cfg,
            #[cfg(feature = "speed")]
            dot_kernel: crate::reduce::dot,
            collect: None,
            #[cfg(feature = "host")]
            host_op: None,
            #[cfg(feature = "host")]
            host_numeric: None,
            #[cfg(feature = "host")]
            on_parsed: None,
            #[cfg(feature = "wide-args")]
            extra_args: Vec::new(),
            #[cfg(feature = "host")]
            adopt: None,
            #[cfg(feature = "host")]
            f32_floats: false,
            #[cfg(feature = "host")]
            ipc_float_reads: false,
            #[cfg(feature = "host")]
            post: false,
            #[cfg(feature = "kgpy-only")]
            kgpy_only: None,
            globals: Vec::new(),
            gscope: Vec::new(),
            scopes: alloc::vec![Scope::Plain],
            exports: Vec::new(),
            link: Vec::new(),
            generation: 1,
            journal: None,
            stack_base: 0,
            running: 0,
            void: false,
            max_stack_seen: 0,
            slots: Vec::new(),
            frames: Vec::new(),
            lex_base: 0,
            fmods: Vec::new(),
            cur_mod: 0,
            modules: Vec::new(),
            mod_base: 0,
            shadow: Vec::new(),
            hooks,
            depth: 0,
            ticks: 0,
            frame_seq: 0,
            lazy_cache: core::cell::RefCell::new(Vec::new()),
            lazy_stats: core::cell::Cell::new((0, 0, 0)),
            body_cache: core::cell::RefCell::new([None, None, None, None, None, None, None, None]),
            body_next: Cell::new(0),
            layer_pool: Vec::new(),
            module: None,
            mod_classic: None,
            max_depth_seen: 0,
            startup_oom: false,
        };
        ip.register(".dget", 3, Rc::new(sys_dget));
        ip
    }

    pub fn try_new(cfg: Config, hooks: Box<dyn Hooks>) -> Result<Interp> {
        let syms = Interner::try_new()?;
        let mut scopes = try_vec(1)?;
        scopes.push(Scope::Plain);
        let mut ip = Interp {
            syms,
            evaluation_state: crate::value::EvaluationState::new(cfg.max_nest),
            cfg,
            #[cfg(feature = "speed")]
            dot_kernel: crate::reduce::dot,
            collect: None,
            #[cfg(feature = "host")]
            host_op: None,
            #[cfg(feature = "host")]
            host_numeric: None,
            #[cfg(feature = "host")]
            on_parsed: None,
            #[cfg(feature = "wide-args")]
            extra_args: Vec::new(),
            #[cfg(feature = "host")]
            adopt: None,
            #[cfg(feature = "host")]
            f32_floats: false,
            #[cfg(feature = "host")]
            ipc_float_reads: false,
            #[cfg(feature = "host")]
            post: false,
            #[cfg(feature = "kgpy-only")]
            kgpy_only: None,
            globals: Vec::new(),
            gscope: Vec::new(),
            scopes,
            exports: Vec::new(),
            link: Vec::new(),
            generation: 1,
            journal: None,
            stack_base: 0,
            running: 0,
            void: false,
            max_stack_seen: 0,
            slots: Vec::new(),
            frames: Vec::new(),
            lex_base: 0,
            fmods: Vec::new(),
            cur_mod: 0,
            modules: Vec::new(),
            mod_base: 0,
            shadow: Vec::new(),
            hooks,
            depth: 0,
            ticks: 0,
            frame_seq: 0,
            lazy_cache: core::cell::RefCell::new(Vec::new()),
            lazy_stats: core::cell::Cell::new((0, 0, 0)),
            body_cache: core::cell::RefCell::new([None, None, None, None, None, None, None, None]),
            body_next: Cell::new(0),
            layer_pool: Vec::new(),
            module: None,
            mod_classic: None,
            max_depth_seen: 0,
            startup_oom: false,
        };
        ip.try_register(".dget", 3, Rc::new(sys_dget))?;
        Ok(ip)
    }

    pub fn take_startup_oom(&mut self) -> bool {
        core::mem::take(&mut self.startup_oom)
    }

    pub fn try_register(&mut self, name: &str, arity: u8, f: NativeFn) -> Result<()> {
        let s = self.syms.intern(name);
        if let Some(e) = self.syms.failure() {
            return Err(e);
        }
        self.try_set_global_raw(s, Value::Fn(Rc::new(Func::native(s, arity, f))))
    }

    pub fn try_set_global_raw(&mut self, s: SymId, v: Value) -> Result<()> {
        let _tag = crate::htag::Scope::new(crate::htag::GLOBALS);
        let i = s.0 as usize;
        if self.globals.len() <= i {
            self.globals.try_reserve(i + 1 - self.globals.len()).map_err(|_| Error::memory())?;
            self.globals.resize(i + 1, None);
        }
        if self.gscope.len() <= i {
            self.gscope.try_reserve(i + 1 - self.gscope.len()).map_err(|_| Error::memory())?;
            self.gscope.resize(i + 1, 0);
        }
        self.globals[i] = Some(v);
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Make a system function available under `name` (`.p`, `.d`, ...). `arity` is the number
    /// of arguments, or `WILDCARD`.
    pub fn register(&mut self, name: &str, arity: u8, f: NativeFn) {
        let s = self.syms.intern(name);
        if self.syms.oom || self.syms.long {
            self.startup_oom = true;
            return;
        }
        self.set_global(s, Value::Fn(Rc::new(Func::native(s, arity, f))));
    }

    /// Define a global from the embedder (a system function, a system variable). Sets
    /// `startup_oom` if there is no memory for the table: for start-up only.
    pub fn set_global(&mut self, s: SymId, v: Value) {
        if self.try_set_global_raw(s, v).is_err() {
            self.startup_oom = true;
        }
    }

    /// SPIKE: remove a global (`del klong['x']`). True if it was defined.
    pub fn undefine_global(&mut self, name: &str) -> bool {
        let Some(s) = self.syms.lookup(name) else { return false };
        match self.globals.get_mut(s.0 as usize) {
            Some(slot) if slot.is_some() => {
                *slot = None;
                self.generation = self.generation.wrapping_add(1);
                true
            }
            _ => false,
        }
    }

    /// The names of every global that is defined (the embedder's `names()`), in symbol order.
    pub fn global_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (i, g) in self.globals.iter().enumerate() {
            if g.is_some() {
                out.push(String::from(self.syms.name(SymId(i as u32))));
            }
        }
        out
    }

    /// The persistent values owned by the evaluator. Call only when it is parked.
    #[cfg(feature = "host")]
    pub fn visit_host_roots(&self, visit: &mut dyn FnMut(&Value), visit_tree: &mut dyn FnMut(&Rc<Tree>)) {
        self.globals.iter().flatten().for_each(&mut *visit);
        for module in &self.modules {
            module.vars.iter().for_each(|(_, value)| visit(value));
            module.export.iter().for_each(&mut *visit);
        }
        self.collect.iter().flatten().for_each(&mut *visit);
        #[cfg(feature = "wide-args")]
        self.extra_args.iter().for_each(&mut *visit);
        self.slots.iter().filter_map(|(_, v)| v.as_ref()).for_each(&mut *visit);
        if let Some(journal) = &self.journal {
            journal.old.iter().filter_map(|(_, v)| v.as_ref()).for_each(&mut *visit);
        }
        self.body_cache.borrow().iter().flatten().for_each(|(_, _, v)| visit(v));
        self.lazy_cache.borrow().iter().for_each(|(_, _, tree, _, _)| visit_tree(tree));
        for layer in self.layer_pool.iter().flatten() {
            match layer {
                Layer::None => {}
                Layer::Tree(tree, _) => visit_tree(tree),
                Layer::Vals(values) => values.iter().for_each(&mut *visit),
                Layer::Slots(slots) => {
                    for arg in slots {
                        match arg {
                            Slot::Hole => {}
                            Slot::Val(value) => visit(value),
                            Slot::Code(tree, _) => visit_tree(tree),
                        }
                    }
                }
            }
        }
    }

    pub fn global(&self, name: &str) -> Option<Value> {
        let s = self.syms.lookup(name)?;
        self.var(s)
    }

    /// `global` for a name that may be qualified: `mgmt.call` is looked up as `mgmt.call` is written (a name that starts with a dot is one
    /// name). For the embedder that calls a function by the name a remote caller sent.
    pub fn global_path(&self, name: &str) -> Option<Value> {

        if let Some(Ok(segs)) = sym::qual_segments(name) {
            // a name made of segments is looked up as `a.b` is (the dots of a name that starts with a dot are part of the name)
            let mut cur = self.var(self.syms.lookup(segs[0])?)?;
            for k in &segs[1..] {
                let next = match &cur {
                    Value::Dict(d) => d.borrow().get(&Value::text(k).ok()?)?.clone(),
                    _ => return None,
                };
                cur = next;
            }
            return Some(cur);
        }
        let s = self.syms.lookup(name)?;
        self.var(s)
    }

    /// The global called exactly `name`, even when the name is made of segments (a host that registered `read.adc` registered that
    /// name, not the entry `adc` of `read`).
    pub fn global_plain(&self, name: &str) -> Option<Value> {
        let s = self.syms.lookup(name)?;
        self.var(s)
    }

    /// Read-only snapshot of `(slots.len(), frames.len(), lex_base, cur_mod, depth)` for verification harnesses.
    pub fn frame_state_snapshot(&self) -> (usize, usize, usize, u16, u32) {
        (self.slots.len(), self.frames.len(), self.lex_base, self.cur_mod, self.depth)
    }

    /// Read-only sum of active dynamic-scope shadow counts across all interned symbols.
    pub fn shadow_sum(&self) -> u64 {
        self.shadow.iter().map(|&c| u64::from(c)).sum()
    }

    /// A global of the running scope by symbol.
    fn var(&self, s: SymId) -> Option<Value> {
        if self.cur_mod == 0 {
            self.global_ref(s).cloned()
        } else {
            self.module_var(s)
        }
    }

    /// Define or replace a global by name (for the embedder: `.a`, `fullpath`).
    pub fn define_global(&mut self, name: &str, v: Value) -> Result<()> {
        let s = self.syms.intern(name);
        if let Some(e) = self.syms.failure() {
            return Err(e);
        }
        self.new_global(s, v)
    }

    // ----- module scopes (design point 1) -----------------------------------------------------

    /// The module that came from the file with this cache key: (its id, whether its body has finished). A module that was let go is not found.
    pub fn module_find(&self, key: &str) -> Option<(u16, bool)> {
        let i = self.modules.iter().position(|m| m.key == key)?;
        Some((self.mod_base + i as u16 + 1, self.modules[i].done))
    }

    /// The directory of the file module `id` came from, and whether it is a file of the library.
    pub fn module_dir(&self, id: u16) -> Option<(&str, bool)> {
        self.mslot(id).and_then(|i| self.modules.get(i)).map(|m| (m.dir.as_str(), m.lib))
    }

    pub fn module_done(&mut self, id: u16) {
        if let Some(m) = self.mslot(id).and_then(|i| self.modules.get_mut(i)) {
            m.done = true;
        }
    }

    /// The cache keys of the modules whose bodies are running, outermost first.
    pub fn module_loading(&self) -> Vec<&str> {
        self.modules.iter().filter(|m| !m.done && !m.key.is_empty()).map(|m| m.key.as_str()).collect()
    }

    /// Where module `id` is in `modules`, when it still is.
    fn mslot(&self, id: u16) -> Option<usize> {
        (id.checked_sub(self.mod_base)? as usize).checked_sub(1)
    }

    /// A new module scope, empty; its id is what `module_run` and `Tree::module` take.
    pub fn module_new(&mut self, key: &str, dir: &str, lib: bool) -> Result<u16> {
        if self.mod_base as usize + self.modules.len() >= (u16::MAX - 1) as usize {
            return Err(Error::range("too many modules"));
        }
        self.modules.try_reserve(1).map_err(|_| Error::memory())?;
        if self.modules.is_empty() {
            // (frames are tagged with their module from now on: the ones that are on the stack belong to the program's own scope)
            self.fmods.clear();
            self.fmods.try_reserve(self.frames.len() + 1).map_err(|_| Error::memory())?;
            self.fmods.resize(self.frames.len(), 0);
        }
        let (key, dir) = (crate::value::try_str(key)?, crate::value::try_str(dir)?);
        self.modules.push(ModScope { key, dir, lib, ..ModScope::default() });
        Ok(self.mod_base + self.modules.len() as u16)
    }

    /// Let go of what a module scope holds (a module whose body failed); its id is not used again.
    pub fn module_drop(&mut self, id: u16) {
        if let Some(m) = self.mslot(id).and_then(|i| self.modules.get_mut(i)) {
            *m = ModScope::default();
        }
    }

    /// Let go of the modules nothing refers to any more (design point 3 follow-up, principle 4: nothing is held that no value refers to).
    /// A retained module namespace, function or projection keeps its defining scope. Check between top-level statements so
    /// that dropping the final external reference frees the module before its next load.
    #[inline(never)]
    fn sweep_modules(&mut self) {
        if self.modules.is_empty() || self.running != 1 || !self.frames.is_empty() {
            return;
        }
        // (the recent function bodies are cached as values: they would count as references)
        if let Ok(mut c) = self.body_cache.try_borrow_mut() {
            *c = [None, None, None, None, None, None, None, None];
        }
        for m in &mut self.modules {
            m.projections.retain(|p| p.strong_count() != 0);
        }
        let Some(live) = module_refs::live_modules(&self.modules, self.mod_base) else { return };
        for (i, keep) in live.iter().enumerate() {
            if !keep && self.modules[i].export.is_some() {
                self.modules[i] = ModScope::default();
            }
        }
        // when every module has gone the table goes too (a board gives back what it had; ids start again: a function of a module that was
        // let go has nothing to run in)
        if self.modules.iter().all(|m| m.key.is_empty()) && self.fmods.is_empty() {
            self.mod_base += self.modules.len() as u16;
            self.modules = Vec::new();
            self.fmods = Vec::new();
        }
    }

    /// The module scope that is running (0: the program's own).
    pub fn current_module_id(&self) -> u16 {
        self.cur_mod
    }

    /// Fix the dictionary a module exports. False when it already has one (`.export` twice).
    pub fn module_set_export(&mut self, id: u16, d: Value) -> bool {
        match self.mslot(id).and_then(|i| self.modules.get_mut(i)) {
            Some(m) if m.export.is_none() => {
                m.export = Some(d);
                true
            }
            _ => false,
        }
    }

    /// The variable `name` of module `id` (`export`, once the body has run).
    pub fn module_get(&self, id: u16, name: &str) -> Option<Value> {
        let s = self.syms.lookup(name)?;
        let m = self.mslot(id).and_then(|i| self.modules.get(i))?;
        let i = m.vars.binary_search_by_key(&s, |e| e.0).ok()?;
        Some(m.vars[i].1.clone())
    }

    /// Take the variable `name` out of module `id` (the interface variable once it has been read: the scope keeps no second copy of
    /// what the interface holds, so a module nothing refers to can be let go).
    pub fn module_remove(&mut self, id: u16, name: &str) {
        let Some(s) = self.syms.lookup(name) else { return };
        if let Some(m) = self.mslot(id).and_then(|i| self.modules.get_mut(i)) {
            if let Ok(i) = m.vars.binary_search_by_key(&s, |e| e.0) {
                m.vars.remove(i);
            }
        }
    }

    /// A function value written as `name(a;b;c;d)::{body}` (named parameters, so any number of them): the function, with nothing defined.
    /// For a host that builds a function of more arguments than a native one takes.
    pub fn function_from_text(&mut self, text: &str) -> Result<Value> {
        let mut module: Option<String> = None;
        let p = parse::parse(text, "<function>", &mut self.syms, &mut module, 0, self.cfg.max_depth, None)?;
        p.tree.module.set(self.cur_mod);
        let [stmt] = p.stmts[..] else { return Err(Error::internal("function_from_text: one statement expected")) };
        let Node::Dyad { r, .. } = p.tree.node(stmt) else { return Err(Error::internal("function_from_text: an assignment expected")) };
        let r = *r;
        self.eval(&p.tree, r, false)
    }

    pub fn module_export(&self, id: u16) -> Option<Value> {
        self.mslot(id).and_then(|i| self.modules.get(i)).and_then(|m| m.export.clone())
    }

    /// Run `text` as the body of module `id`: its top-level names are the module's, its functions run in it. The loader's frames and
    /// classic `.module` state are not seen and are given back. Streamed, as a load is.
    pub fn module_run(&mut self, id: u16, text: String, name: &str) -> Result<Option<Value>> {
        let saved = (self.cur_mod, self.module.take(), self.mod_classic.take());
        self.cur_mod = id;
        let r = self.run_prog_mode(Prog::Owned(text), name, true);
        self.cur_mod = saved.0;
        self.module = saved.1;
        self.mod_classic = saved.2;
        r
    }

    /// `module_run` of a text that lives for ever.
    pub fn module_run_static(&mut self, id: u16, text: &'static str, name: &str) -> Result<Option<Value>> {
        let saved = (self.cur_mod, self.module.take(), self.mod_classic.take());
        self.cur_mod = id;
        let r = self.run_prog_mode(Prog::Static(text), name, true);
        self.cur_mod = saved.0;
        self.module = saved.1;
        self.mod_classic = saved.2;
        r
    }

    pub fn format(&self, v: &Value) -> String {
        crate::fmt::to_string(&self.syms, v)
    }

    /// Measure the native stack from here, against `limit`, for a thread that re-enters a running interpreter (a callback or a
    /// loop on another thread: its stack is not the one the outer run started on). Returns what `restore_stack` puts back.
    pub fn rebase_stack(&mut self, limit: Option<usize>) -> (usize, Option<usize>, usize) {
        let prev = (self.stack_base, self.cfg.stack_limit, self.max_stack_seen);
        self.stack_base = stack_here();
        self.cfg.stack_limit = limit;
        self.max_stack_seen = 0;
        prev
    }

    /// Put back what `rebase_stack` returned (the high-water mark keeps the larger of the two).
    pub fn restore_stack(&mut self, prev: (usize, Option<usize>, usize)) {
        self.stack_base = prev.0;
        self.cfg.stack_limit = prev.1;
        self.max_stack_seen = self.max_stack_seen.max(prev.2);
    }

    fn stack(&self) -> Option<(usize, usize)> {
        self.cfg.stack_limit.map(|l| (if self.running == 0 { stack_here() } else { self.stack_base }, l))
    }

    pub fn parse(&mut self, text: &str, name: &str) -> Result<Parsed> {
        let stack = self.stack();
        parse::parse(text, name, &mut self.syms, &mut self.module, self.cfg.strict, self.cfg.max_depth, stack)
    }

    fn parse_prog(&mut self, prog: Prog, name: &str) -> Result<Parsed> {
        match prog {
            Prog::Text(text) => self.parse(text, name),
            Prog::Static(text) => self.parse(text, name),
            Prog::Owned(text) => {
                let stack = self.stack();
                parse::parse_owned(text, name, &mut self.syms, &mut self.module, self.cfg.strict, self.cfg.max_depth, stack)
            }
        }
    }

    /// Parse and run a program: every statement in order; the value of the last one, or `None`
    /// for a program without statements. May be called from a system function (`.l`, `.E`):
    /// the program then runs where the call was made, and sees the locals of its callers.
    pub fn run(&mut self, text: &str, name: &str) -> Result<Option<Value>> {
        self.run_prog(Prog::Text(text), name)
    }

    /// `run` of a program that is handed over, one statement at a time: each is parsed, evaluated and let go before the next is read.
    /// What differs from `run`, which parses the whole program first (as KlongPy does): a syntax error after some statements comes
    /// after they have run, as if they had been typed at the prompt.
    pub fn run_streamed_owned(&mut self, text: String, name: &str) -> Result<Option<Value>> {
        self.run_prog_mode(Prog::Owned(text), name, true)
    }

    fn run_prog(&mut self, prog: Prog, name: &str) -> Result<Option<Value>> {
        self.run_prog_mode(prog, name, false)
    }

    fn run_prog_mode(&mut self, prog: Prog, name: &str, streamed: bool) -> Result<Option<Value>> {
        let _scope = self.evaluation_state.enter(self.cfg.max_nest, self.running != 0);
        if self.running == 0 {
            self.stack_base = stack_here();
        }
        self.running += 1;
        let r = if streamed { self.run_streamed(prog, name) } else { self.run_parsed(prog, name) };
        self.running -= 1;
        if self.running == 0 {
            // between two programs the pools of vectors made for speed (and the recent function bodies, each of
            // which keeps its parse tree) give their memory back: a board has no memory to keep for them
            self.release_caches();
        }
        r
    }

    fn run_parsed(&mut self, prog: Prog, name: &str) -> Result<Option<Value>> {
        let p = self.parse_prog(prog, name)?;
        let scopes_len = self.scopes.len();
        let r = self.run_parsed_tree(&p);
        if r.is_err() || p.saw_module || self.scopes.len() != scopes_len || (self.cur_mod != 0 && self.module != self.mod_classic) {
            self.sync_module_from_scope();
        }
        r
    }

    fn run_parsed_tree(&mut self, p: &Parsed) -> Result<Option<Value>> {
        p.tree.module.set(self.cur_mod);
        #[cfg(feature = "host")]
        if self.running == 1 {
            if let Some(h) = self.on_parsed.clone() {
                h(self)?;
            }
        }
        let frames = self.frames.len();
        let depth = self.depth;
        let mut last = None;
        for &s in &p.stmts {
            self.void = false;
            self.check_statement(&p.tree, s)?;
            match self.eval(&p.tree, s, true) {
                Ok(v) => {
                    if self.running == 1 {
                        if let Some(c) = self.collect.as_mut() {
                            try_push(c, v.clone())?;
                        }
                    }
                    last = Some(v);
                    if !self.modules.is_empty() {
                        self.sweep_modules();
                    }
                }
                Err(e) => {
                    // unwind whatever the failed statement left behind
                    while self.frames.len() > frames {
                        self.pop_frame();
                    }
                    self.depth = depth;
                    return Err(e);
                }
            }
        }
        if self.void && matches!(last, Some(Value::Undefined)) {
            last = None;
        }
        self.void = false;
        Ok(last)
    }

    /// `run_parsed` one statement at a time: each is parsed (its tokens from a window of the text, its tree its own), evaluated and
    /// let go before the next is read, so that what a load holds at once is one statement and what it keeps (the function bodies).
    #[inline(never)]
    /// A top-level statement of a form the language has retired (`module::discarded_extern`).
    fn check_statement(&self, tree: &Tree, s: NodeId) -> Result<()> {
        if crate::module::discarded_extern(tree, &self.syms, s) {
            let e = Error::typ(crate::module::DISCARDED_EXTERN);
            #[cfg(feature = "diag")]
            let e = e.with_hint(crate::module::DISCARDED_EXTERN_HINT);
            return Err(match tree.span(s) {
                Some(sp) => {
                    let mut e = e.with_span(sp);
                    e.source = tree.source.clone();
                    e
                }
                None => e,
            });
        }
        Ok(())
    }

    fn run_streamed(&mut self, prog: Prog, name: &str) -> Result<Option<Value>> {
        let text: alloc::borrow::Cow<'static, str> = match prog {
            Prog::Text(t) => alloc::borrow::Cow::Owned(crate::value::try_str(t)?),
            Prog::Owned(t) => alloc::borrow::Cow::Owned(t),
            Prog::Static(t) => alloc::borrow::Cow::Borrowed(t),
        };
        let source = Rc::new(crate::error::Source { name: crate::value::try_str(name)?, text });
        let frames = self.frames.len();
        let depth = self.depth;
        let mut last = None;
        let mut pos = 0usize;
        let mut ctx: Option<Rc<crate::value::LazyCtx>> = None;
        loop {
            let stack = self.stack();
            let mut window = 256usize; // (a statement that needs more finds it: the parser doubles it)
            if ctx.as_ref().map(|c| (&c.module, c.strict, c.mid)) != Some((&self.module, self.cfg.strict, self.cur_mod)) {
                let module = crate::value::try_opt_str(self.module.as_deref())?;
                ctx = Some(Rc::new(crate::value::LazyCtx { module, mid: self.cur_mod, strict: self.cfg.strict }));
            }
            let next = parse::parse_next(&source, pos, source.text.len(), &mut window, ctx.clone(), &mut self.syms, &mut self.module, self.cfg.strict, self.cfg.max_depth, stack)?;
            if next.skipped {
                pos = next.end;
                continue;
            }
            let Some(p) = next.parsed else { break };
            p.tree.module.set(self.cur_mod);
            let scopes_len = self.scopes.len();
            let mut res = Ok(());
            for &s in &p.stmts {
                self.void = false;
                match self.check_statement(&p.tree, s).and_then(|()| self.eval(&p.tree, s, true)) {
                    Ok(v) => {
                        last = Some(v);
                        if !self.modules.is_empty() {
                            self.sweep_modules();
                        }
                    }
                    Err(e) => {
                        while self.frames.len() > frames {
                            self.pop_frame();
                        }
                        self.depth = depth;
                        res = Err(e);
                        break;
                    }
                }
            }
            if res.is_err() || p.saw_module || self.scopes.len() != scopes_len || (self.cur_mod != 0 && self.module != self.mod_classic) {
                self.sync_module_from_scope();
            }
            res?;
            if next.last {
                break;
            }
            pos = next.end;
        }
        if self.void && matches!(last, Some(Value::Undefined)) {
            last = None;
        }
        self.void = false;
        Ok(last)
    }

    /// What a system function returns when it has nothing to return (`.module`, `.cc`, a load
    /// of an empty file). It is `:undefined` inside an expression; a program whose last
    /// statement ends this way has no value, and nothing is printed for it.
    pub fn no_value(&mut self) -> Value {
        self.void = true;
        Value::Undefined
    }

    /// Read one data object (a number, a string, a char, a symbol, a list or a dictionary
    /// literal) from the start of `text`: the number of bytes it took and the value, or `None`
    /// when there is nothing but blanks. For `.r` and `.rs`.
    /// The warnings the parser has recorded since they were last taken (strict level 0), in source order, once each, as KlongPy lists
    /// them: a list or dictionary left open inside another that is left open is one warning.
    #[cfg(feature = "diag")]
    pub fn take_warnings(&mut self) -> Vec<crate::sym::Warning> {
        let mut ws = core::mem::take(&mut self.syms.warnings);
        ws.sort_by_key(|w| w.span);
        let mut out: Vec<crate::sym::Warning> = Vec::new();
        let mut open_seen = false;
        for w in ws {
            if out.iter().any(|o| o.span == w.span && o.code == w.code) {
                continue;
            }
            if w.code == "unterminated-list" || w.code == "unterminated-dict" {
                if open_seen {
                    continue;
                }
                open_seen = true;
            }
            out.push(w);
        }
        out
    }

    /// What Python-side code asks of a function value: arity, parameter names, locals, source text, whether it is a projection and what it
    /// has bound. `None` for a value that is not a function.
    #[cfg(feature = "diag")]
    pub fn fn_info(&mut self, v: &Value) -> Option<FnInfo> {
        let mut info = FnInfo::default();
        let func = match v {
            Value::Fn(f) => f.clone(),
            Value::Prim(op) => {
                info.arity = match ops::by_id(*op) {
                    Some(d) if d.dyad.is_some() => 2,
                    _ => 1,
                };
                info.kind = "operator";
                return Some(info);
            }
            _ => return None,
        };
        info.arity = crate::fmt::func_arity(&func);
        let (tree, node) = match &*func {
            Func::Code { tree, node, .. } => (tree.clone(), *node),
            Func::Lazy(l) => match self.materialize(l) {
                Ok(t) => t,
                Err(_) => {
                    info.kind = "function";
                    return Some(info);
                }
            },
            Func::Proj { f, args, .. } => {
                info.kind = "projection";
                info.projection = true;
                info.callee = Some(f.clone());
                for a in args {
                    info.bound.push(match a {
                        Slot::Val(v) => Some(v.clone()),
                        // a value written in the call (`r::f(10)`): a literal is itself, an expression its text
                        Slot::Code(t, n) => match (t.node(*n), t.source.as_ref(), t.span(*n)) {
                            (Node::Lit(v), _, _) => Some(v.clone()),
                            (_, Some(src), Some((s, e))) => Some(Value::Str(Rc::new(crate::value::Text::new(String::from(&src.text.as_ref()[s as usize..e as usize]))))),
                            _ => Some(Value::Undefined),
                        },
                        Slot::Hole => None,
                    });
                }
                // a short call (`f(10)` of a function of three arguments) leaves the arguments it did not reach as holes
                if let Some(a) = self.fn_info_arity_of(f) {
                    while info.bound.len() < a as usize {
                        info.bound.push(None);
                    }
                }
                return Some(info);
            }
            Func::Native { name, arity, .. } => {
                info.kind = "native";
                info.name = Some(String::from(self.syms.name(*name)));
                info.arity = if *arity == WILDCARD { 0 } else { *arity };
                return Some(info);
            }
        };
        let text: Option<&str> = tree.source.as_ref().map(|s| s.text.as_ref());
        let name_of = |s: u32| String::from(self.syms.name(SymId(s)).split('`').next().unwrap_or(""));
        let body = match tree.node(node) {
            Node::Fn { a, args, has_args, .. } => {
                if *has_args {
                    let callee = self.node_value(&tree, *a);
                    // a short call (`f()` of a function of one argument) is a projection too: the arguments it did not reach are holes
                    let short = self.fn_info_arity_of(&callee).is_some_and(|n| (tree.ids(*args).len() as u8) < n);
                    info.projection = short || tree.ids(*args).iter().any(|&q| q == NONE.0);
                    for &q in tree.ids(*args) {
                        info.bound.push(if q == NONE.0 {
                            None
                        } else {
                            match (tree.node(NodeId(q)), text, tree.span(NodeId(q))) {
                                (Node::Lit(v), _, _) => Some(v.clone()),
                                (_, Some(t), Some((s, e))) => Some(Value::Str(Rc::new(crate::value::Text::new(String::from(&t[s as usize..e as usize]))))),
                                _ => Some(Value::Undefined),
                            }
                        });
                    }
                    if let Some(n) = self.fn_info_arity_of(&callee) {
                        while info.bound.len() < n as usize {
                            info.bound.push(None);
                        }
                    }
                    info.callee = Some(callee);
                }
                *a
            }
            _ => node,
        };
        info.kind = if info.projection { "projection" } else { "function" };
        if let Node::Body { locals, params, has_params, .. } = tree.node(body) {
            info.locals = tree.ids(*locals).iter().map(|&s| name_of(s)).collect();
            if *has_params {
                info.params = Some(tree.ids(*params).iter().map(|&s| name_of(s)).collect());
            }
        }
        if let (Some(t), Some((s, e))) = (text, tree.span(node)) {
            info.source = Some(String::from(&t[s as usize..e as usize]));
            info.span = Some((s, e));
            info.span_chars = Some((t[..s as usize].chars().count(), t[..e as usize].chars().count()));
        }
        Some(info)
    }

    /// The number of arguments a function value takes (what a short call is short of).
    #[cfg(feature = "diag")]
    fn fn_info_arity_of(&self, f: &Value) -> Option<u8> {
        match f {
            Value::Fn(func) => match &**func {
                Func::Proj { .. } => None,
                other => Some(crate::fmt::func_arity(other)).filter(|&a| a != WILDCARD),
            },
            _ => None,
        }
    }

    pub fn read_datum(&mut self, text: &str) -> Result<Option<(usize, Value)>> {
        let stack = self.stack();
        parse::read_datum(text, &mut self.syms, &mut self.module, self.cfg.max_depth, stack)
    }

    /// `read_datum` with whether the object is complete (see `parse::read_datum_ex`); `used` is a byte offset into `text`.
    pub fn read_datum_ex(&mut self, text: &str) -> Result<Option<(usize, Value, bool)>> {
        let stack = self.stack();
        parse::read_datum_ex(text, &mut self.syms, &mut self.module, self.cfg.max_depth, stack)
    }

    /// Run at program-global scope (`.E`), outside the caller's frames and private file module.
    /// Classic `.module` blocks still follow the normal program-global lookup rules.
    pub fn run_global(&mut self, text: &str, name: &str) -> Result<Option<Value>> {
        let frames = core::mem::take(&mut self.frames);
        let fmods = core::mem::take(&mut self.fmods);
        let shadow = core::mem::take(&mut self.shadow);
        let base = core::mem::take(&mut self.lex_base);
        let prev_mod = core::mem::take(&mut self.cur_mod);
        let prev_module = self.module.take();
        self.sync_module_from_scope();
        let r = self.run(text, name);
        self.cur_mod = prev_mod;
        if prev_mod != 0 && prev_module.as_deref() == self.mod_classic.as_deref() {
            self.module = prev_module;
        } else {
            if self.module.is_none() {
                self.module = prev_module;
            }
            self.sync_module_from_scope();
        }
        self.lex_base = base;
        self.frames = frames;
        self.fmods = fmods;
        self.shadow = shadow;
        r
    }

    /// Run a program as a load (`.l`): when it fails, the global definitions it made or
    /// replaced, and the modules it opened, are undone, so that a failed load leaves nothing
    /// half-defined. (What it did to a dictionary or wrote to a channel stays done.) Loads
    /// nest; the outermost one decides.
    pub fn load(&mut self, text: &str, name: &str) -> Result<Option<Value>> {
        self.load_prog(Prog::Text(text), name)
    }

    /// `load` of a text that is handed over: it is kept as the copy that error messages are cut from, not copied (a library is not held twice).
    pub fn load_owned(&mut self, text: String, name: &str) -> Result<Option<Value>> {
        self.load_prog(Prog::Owned(text), name)
    }

    /// `load` of a text that lives for ever (a library in the image's flash): it is read where it is, with no copy in RAM.
    pub fn load_static(&mut self, text: &'static str, name: &str) -> Result<Option<Value>> {
        self.load_prog(Prog::Static(text), name)
    }

    fn load_prog(&mut self, prog: Prog, name: &str) -> Result<Option<Value>> {
        if self.journal.is_some() {
            return self.run_prog_mode(prog, name, true);
        }
        let module = crate::value::try_opt_str(self.module.as_deref())?;
        let mod_classic = crate::value::try_opt_str(self.mod_classic.as_deref())?;
        for g in self.gscope.iter_mut() {
            *g &= !JOURNALED;
        }
        self.journal = Some(Journal { old: Vec::new(), scopes: self.scopes.len(), exports: self.exports.len(), module, mod_classic });
        let r = self.run_prog_mode(prog, name, true);
        if let Some(j) = self.journal.take() {
            if r.is_err() {
                for (s, old) in j.old.into_iter().rev() {
                    if let Some(slot) = self.globals.get_mut(s.0 as usize) {
                        *slot = old;
                    }
                }
                self.scopes.truncate(j.scopes.max(1));
                self.exports.truncate(j.exports);
                self.module = j.module;
                self.mod_classic = j.mod_classic;
                self.generation = self.generation.wrapping_add(1);
            }
        }
        r
    }

    // ----- modules ---------------------------------------------------------------------------

    /// `.module(:name)` at run time: a module scope. The names assigned at top level while
    /// it is the newest scope belong to it (the parser has already qualified them).
    /// The name of the module the program is in, `None` outside any.
    pub fn current_module(&self) -> Option<&str> {
        self.module.as_deref()
    }

    pub fn module_start(&mut self, name: &str) -> Result<()> {
        if self.cur_mod != 0 {
            // (in a module file the names of a block belong to the file's scope)
            self.mod_classic = Some(crate::value::try_str(name)?);
            return Ok(());
        }
        let s = self.syms.intern(name);
        if let Some(e) = self.syms.failure() {
            return Err(e);
        }
        self.push_scope(Scope::Module(s))
    }

    /// What `.module(:name)` does, for a host that is not running a program: the parser reads the following programs in the module `name` and the
    /// names assigned at top level belong to it; `None` is `.module(0)`.
    pub fn set_module(&mut self, name: Option<&str>) -> Result<()> {
        match name {
            Some(n) => {
                let owned = crate::value::try_str(n)?;
                self.module_start(n)?;
                self.module = Some(owned);
            }
            None => {
                self.module_stop()?;
                self.module = None;
            }
        }
        Ok(())
    }

    /// `.module(0)`: a new plain scope on top of the module.
    pub fn module_stop(&mut self) -> Result<()> {
        if self.cur_mod != 0 {
            self.mod_classic = None;
            return Ok(());
        }
        self.push_scope(Scope::Plain)
    }

    fn push_scope(&mut self, sc: Scope) -> Result<()> {
        if self.scopes.len() >= (JOURNALED - 1) as usize {
            return Err(Error::range("too many modules"));
        }
        self.scopes.try_reserve(1).map_err(|_| Error::memory())?;
        try_push(&mut self.scopes, sc)?;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Synchronize `self.module` with the topmost active scope after program evaluation
    /// (or with `self.mod_classic` inside a file module).
    fn sync_module_from_scope(&mut self) {
        let target = if self.cur_mod != 0 {
            self.mod_classic.as_deref()
        } else {
            match self.scopes.last() {
                Some(Scope::Module(id)) => Some(self.syms.name(*id)),
                _ => None,
            }
        };
        match target {
            None => {
                self.module = None;
            }
            Some(name) => {
                if self.module.as_deref() == Some(name) {
                    return;
                }
                if let Some(ref mut cur) = self.module {
                    if cur.capacity() >= name.len() {
                        cur.clear();
                        cur.push_str(name);
                        return;
                    }
                }
                self.module = None;
                self.module = crate::value::try_str(name).ok();
            }
        }
    }

    /// The module the parser is in (`.module` switches it while it parses).
    pub fn parse_module(&self) -> Option<&str> {
        self.module.as_deref()
    }

    #[inline]
    fn has_global(&self, s: SymId) -> bool {
        matches!(self.globals.get(s.0 as usize), Some(Some(_)))
    }

    /// The global a read of `s` yields. Without modules that is its own; with them, KlongPy's
    /// walk through the scopes from the newest: a plain scope holds a name as written; a
    /// module scope answers a plain name with its own variable of that name (`unit` finds
    /// `unit` of module `geo`); and a module's name that the module does not define is looked
    /// up, as a plain name, in the scopes older than the module.
    #[inline]
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_global_ref")]
    fn global_ref(&self, s: SymId) -> Option<&Value> {
        if self.scopes.len() <= 1 {
            return self.globals.get(s.0 as usize)?.as_ref();
        }
        let t = self.resolve_global(s)?;
        self.globals.get(t.0 as usize)?.as_ref()
    }

    #[inline(never)]
    fn resolve_global(&self, s: SymId) -> Option<SymId> {
        let cell = self.link.get(s.0 as usize);
        if let Some(c) = cell {
            let (g, t) = c.get();
            if g == self.generation {
                return if t == NO_LINK { None } else { Some(SymId(t)) };
            }
        }
        let t = self.resolve_uncached(s);
        if let Some(c) = cell {
            c.set((self.generation, t.map(|t| t.0).unwrap_or(NO_LINK)));
        }
        t
    }

    fn resolve_uncached(&self, s: SymId) -> Option<SymId> {
        match self.syms.name(s).split_once('`') {
            None => self.resolve_plain(s, usize::MAX),
            Some((base, module)) => {
                if self.has_global(s) {
                    return Some(s);
                }
                let limit = self.scopes.iter().rposition(|sc| matches!(sc, Scope::Module(n) if self.syms.name(*n) == module))?;
                self.resolve_plain(self.syms.lookup(base)?, limit)
            }
        }
    }

    /// The newest scope older than `limit` that answers the plain name `b`.
    fn resolve_plain(&self, b: SymId, limit: usize) -> Option<SymId> {
        let mut best: Option<(usize, SymId)> = None;
        if self.has_global(b) {
            let sc = (self.gscope.get(b.0 as usize).copied().unwrap_or(0) & !JOURNALED) as usize;
            if sc < limit {
                best = Some((sc, b));
            }
        }
        for &(base, sc, q) in &self.exports {
            let sc = sc as usize;
            if base == b && sc < limit && best.map(|(bs, _)| sc > bs).unwrap_or(true) && self.has_global(q) {
                best = Some((sc, q));
            }
        }
        best.map(|(_, t)| t)
    }

    // ----- ticks ---------------------------------------------------------------------------

    #[inline]
    pub(crate) fn tick(&mut self) -> Result<()> {
        self.ticks = self.ticks.wrapping_add(1);
        if self.ticks & self.cfg.tick_mask as u64 == 0 {
            return self.slow_tick();
        }
        // Every call and every adverb iteration allocates a little through paths that cannot
        // fail (frames, reference counts); a long run of them would use up the reserve between
        // two slow ticks. Ask every time: it is two loads.
        if let Some(probe) = self.cfg.mem_probe {
            if probe() {
                return Err(Error::memory());
            }
        }
        Ok(())
    }

    #[cold]
    fn slow_tick(&mut self) -> Result<()> {
        if self.hooks.tick() {
            return Err(Error::interrupt());
        }
        if let Some(flag) = self.cfg.interrupt {
            // load and store, not swap: targets without compare-and-swap (thumbv6m, riscv32imc)
            // have no atomic read-modify-write
            if flag.load(Ordering::Relaxed) {
                flag.store(false, Ordering::Relaxed);
                return Err(Error::interrupt());
            }
        }
        if let Some(limit) = self.cfg.step_limit {
            if self.ticks > limit {
                return Err(Error::interrupt());
            }
        }
        if let Some(probe) = self.cfg.mem_probe {
            if probe() {
                return Err(Error::memory());
            }
        }
        Ok(())
    }

    // ----- variables: dynamic scope ----------------------------------------------------------

    #[inline(always)]
    fn grow_shadow(&mut self, i: usize) -> Result<()> {
        if self.shadow.len() <= i {
            return self.grow_shadow_to(i);
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn grow_shadow_to(&mut self, i: usize) -> Result<()> {
        let more = i + 1 - self.shadow.len();
        self.shadow.try_reserve(more).map_err(|_| Error::memory())?;
        self.shadow.resize(i + 1, 0);
        Ok(())
    }

    /// Put the argument `(s, v)` of a call that is being made on the slots, after the `k` that are there already (arguments are evaluated one
    /// after another, and what they call opens and closes its own frames above them). On failure the `k` are given back.
    #[inline(always)]
    fn arg(&mut self, k: usize, s: SymId, v: Value) -> Result<()> {
        if let Err(e) = try_push(&mut self.slots, (s, Some(v))) {
            self.drop_args(k);
            return Err(e);
        }
        Ok(())
    }

    /// `r`, with the `k` arguments of the call being made given back when it is an error.
    #[inline(always)]
    fn args_or<T>(&mut self, k: usize, r: Result<T>) -> Result<T> {
        if r.is_err() {
            self.drop_args(k);
        }
        r
    }

    /// The `n` arguments on top of the slots become a new frame, with room for `extra` more bindings. On failure they are given back.
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_push_frame")]
    #[inline]
    fn open_frame(&mut self, n: usize, extra: usize) -> Result<()> {
        let r = self.open_frame_in(n, extra);
        if r.is_err() {
            self.drop_args(n);
        }
        r
    }

    fn open_frame_in(&mut self, n: usize, extra: usize) -> Result<()> {
        if self.slots.capacity() - self.slots.len() < extra {
            self.slots.try_reserve(extra).map_err(|_| Error::memory())?;
        }
        self.frames.try_reserve(1).map_err(|_| Error::memory())?;
        if !self.modules.is_empty() {
            self.fmods.try_reserve(1).map_err(|_| Error::memory())?;
        }
        let start = self.slots.len() - n;
        let top = self.slots[start..].iter().map(|(s, _)| s.0 as usize).max().unwrap_or(0);
        self.grow_shadow(top)?;
        // (the room was made above)
        self.frame_seq = self.frame_seq.wrapping_add(1);
        self.frames.push(FrameRef::enter(&self.slots, &mut self.shadow, n, self.frame_seq));
        if !self.modules.is_empty() {
            self.fmods.push(self.cur_mod);
        }
        Ok(())
    }

    /// Bind `s` in the frame that is running (the last, with nothing past it): `open_frame` made room for it.
    #[inline(always)]
    fn frame_add(&mut self, s: SymId, v: Option<Value>) -> Result<()> {
        self.grow_shadow(s.0 as usize)?;
        try_push(&mut self.slots, (s, v))?;
        FrameRef::include_slot(self.frames.last_mut(), &mut self.shadow, s);
        Ok(())
    }

    /// The frame of a call of the function `f`: its `n` arguments, `.f`, and each of `locals` that is not an argument (an unassigned local is
    /// its own symbol; at strict level 2 reading it is an error). On failure, nothing is left.
    fn open_fn_frame(&mut self, n: usize, f: Value, locals: &[u32]) -> Result<()> {
        self.open_frame(n, locals.len() + 1)?;
        let r = self.frame_add(sym::DOT_F, Some(f)).and_then(|()| {
            for &q in locals {
                let s = SymId(q);
                let last = self.frames.len() - 1;
                if !self.slots[self.frame_range(last)].iter().any(|(k, _)| *k == s) {
                    self.frame_add(s, if self.cfg.strict == 2 { None } else { Some(Value::Sym(s)) })?;
                }
            }
            Ok(())
        });
        if r.is_err() {
            self.pop_frame();
        }
        r
    }

    /// The entries of frame `i`, as a range of the slots.
    #[inline]
    fn frame_range(&self, i: usize) -> core::ops::Range<usize> {
        self.frames[i].range()
    }

    /// Create or replace the global `s` itself (no module rule: that is for reads).
    fn try_set_global(&mut self, s: SymId, v: Value) -> Result<()> {
        let _tag = crate::htag::Scope::new(crate::htag::GLOBALS);
        let i = s.0 as usize;
        let n = self.syms.len().max(i + 1);
        if self.globals.len() <= i {
            self.globals.try_reserve(n - self.globals.len()).map_err(|_| Error::memory())?;
            self.globals.resize(n, None);
        }
        if self.gscope.len() <= i {
            self.gscope.try_reserve(n - self.gscope.len()).map_err(|_| Error::memory())?;
            self.gscope.resize(n, 0);
        }
        if self.scopes.len() > 1 && self.link.len() <= i {
            self.link.try_reserve(n - self.link.len()).map_err(|_| Error::memory())?;
            self.link.resize(n, Cell::new((0, NO_LINK)));
        }
        let existed = self.globals[i].is_some();
        if let Some(j) = &mut self.journal {
            if self.gscope[i] & JOURNALED == 0 {
                j.old.try_reserve(1).map_err(|_| Error::memory())?;
                try_push(&mut j.old, (s, self.globals[i].take()))?;
                self.gscope[i] |= JOURNALED;
            }
        }
        if !existed {
            let top = self.scopes.len() - 1;
            self.gscope[i] = top as u16 | (self.gscope[i] & JOURNALED);
            if let Scope::Module(_) = self.scopes[top] {
                if let Some((base, _)) = self.syms.name(s).split_once('`') {
                    // (the name is copied: interning borrows the table)
                    let mut buf = String::new();
                    buf.try_reserve(base.len()).map_err(|_| Error::memory())?;
                    buf.push_str(base);
                    let b = self.syms.intern(&buf);
                    if let Some(e) = self.syms.failure() {
                        return Err(e);
                    }
                    if !self.exports.iter().any(|&(eb, sc, _)| eb == b && sc as usize == top) {
                        self.exports.try_reserve(1).map_err(|_| Error::memory())?;
                        try_push(&mut self.exports, (b, top as u16, s))?;
                    }
                }
            }
            self.generation = self.generation.wrapping_add(1);
        }
        self.globals[i] = Some(v);
        Ok(())
    }

    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_pop_frame")]
    fn pop_frame(&mut self) {
        if let Some(f) = self.frames.pop() {
            if !self.modules.is_empty() {
                self.fmods.pop();
            }
            let start = f.release(&self.slots, &mut self.shadow);
            self.slots.truncate(start);
        }
    }

    /// The slot this scope can see, including a declared but uninitialized local.
    #[inline]
    fn local_slot(&self, s: SymId) -> Option<usize> {
        let module_tags = (!self.modules.is_empty()).then_some((self.fmods.as_slice(), self.cur_mod));
        local_scope::find(&self.frames, &self.slots, &self.shadow, self.lex_base, module_tags, s)
    }

    /// The value of a name: the innermost frame of the running module that binds it, else the module's global, else (a name that starts
    /// with a dot) the system's; `a.b` is `a@"b"` (design point 4).
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_lookup")]
    pub fn lookup(&mut self, s: SymId) -> Result<Option<Value>> {
        if let Some(index) = self.local_slot(s) {
            return match &self.slots[index].1 {
                Some(v) => Ok(Some(v.dup())),
                None => Err(Error::name(crate::msg!("local '{}' read before assignment", self.syms.name(s)))),
            };
        }
        if self.cur_mod == 0 {
            if let Some(v) = self.global_ref(s) {
                return Ok(Some(v.dup()));
            }
        } else if let Some(v) = self.module_var(s) {
            return Ok(Some(v));
        }
        if let Some(base) = self.syms.qual_base(s) {
            return self.qual_get(s, base).map(Some);
        }
        Ok(None)
    }

    /// The global `s` of the running module (no frames, no qualified names): the module's own, then, for a name that starts with a dot,
    /// the system's.
    fn module_var(&self, s: SymId) -> Option<Value> {
        if let Some((_, v)) = self.module_binding(s) {
            return Some(v.clone());
        }
        if self.syms.name(s).starts_with('.') {
            return self.global_ref(s).cloned();
        }
        None
    }

    /// The actual private binding, including names written in a classic module block.
    fn module_binding(&self, s: SymId) -> Option<(SymId, &Value)> {
        let m = self.mslot(self.cur_mod).and_then(|i| self.modules.get(i))?;
        if let Ok(i) = m.vars.binary_search_by_key(&s, |e| e.0) {
            return Some((s, &m.vars[i].1));
        }
        // A classic `.module(:x)` block inside this module: a plain name finds the names the block defined (`gauss` finds `gauss`math`), and
        // a name the block wrote (`gauss`spline`) that the block does not define is the module's own plain name, as it is in the globals.
        if m.classic || self.syms.name(s).contains('`') {
            let name = self.syms.name(s);
            let base = name.split_once('`').map_or(name, |(b, _)| b);
            for (k, v) in &m.vars {
                let kn = self.syms.name(*k);
                if kn == base || kn.split_once('`').is_some_and(|(b, _)| b == base) {
                    return Some((*k, v));
                }
            }
        }
        None
    }

    fn module_set(&mut self, id: u16, s: SymId, v: Value) -> Result<()> {
        // (the table of a module is kept as long as the module is, and given back with it: placed with what is thrown away, the parse, not
        // among the names and tables that stay for good, between which the doublings of a table that grows while a library loads would
        // leave holes: the largest vector of a node that loaded the management library and dropped it lost 6% to them)
        let _tag = crate::htag::Scope::new(crate::htag::TREE);
        let classic = self.syms.name(s).contains('`');
        let Some(m) = self.mslot(id).and_then(|i| self.modules.get_mut(i)) else {
            return Err(Error::system("the module this function belongs to was let go"));
        };
        match m.vars.binary_search_by_key(&s, |e| e.0) {
            Ok(i) => m.vars[i].1 = v,
            Err(i) => {
                m.vars.try_reserve(1).map_err(|_| Error::memory())?;
                m.vars.insert(i, (s, v));
            }
        }
        if classic {
            m.classic = true;
        }
        Ok(())
    }

    /// The running code is in a function of its own module (so a new name is that function's local), not at the top level of a file.
    fn in_fn(&self) -> bool {
        if self.modules.is_empty() {
            return !self.frames.is_empty();
        }
        self.fmods.last() == Some(&self.cur_mod)
    }

    /// Create the global `s` in the running scope.
    fn new_global(&mut self, s: SymId, v: Value) -> Result<()> {
        if self.module_private_global(s) {
            return self.module_set(self.cur_mod, s, v);
        }
        self.try_set_global(s, v)
    }

    fn module_private_global(&self, s: SymId) -> bool {
        self.cur_mod != 0 && !self.syms.name(s).starts_with('.')
    }

    /// The text of the segment `i` of the qualified name `s` (0 is the base, 1 the first key): the text of the name, cut at its dots.
    fn qseg(&self, s: SymId, i: usize) -> &str {
        let name = self.syms.name(s);
        let name = &name[..name.find('`').unwrap_or(name.len())];
        // (the last key is the common one: cut from the end)
        if i == self.syms.qual_keys(s) {
            return name.rsplit('.').next().unwrap_or("");
        }
        name.split('.').nth(i).unwrap_or("")
    }

    #[cold]
    #[cfg_attr(not(feature = "diag"), allow(unused_variables))]
    fn not_a_dict(&self, s: SymId, i: usize, v: &Value) -> Error {
        Error::typ(crate::dmsg!("not a dictionary", "{}: {} is not a dictionary (it is {})", self.plain(s), self.qual_path(s, i), v.describe()))
    }

    /// The text of `a.b` up to the segment `n` (the base is segment 0).
    #[cfg(feature = "diag")]
    fn qual_path(&self, s: SymId, n: usize) -> String {
        let mut p = String::from(self.qseg(s, 0));
        for i in 1..=n {
            p.push('.');
            p.push_str(self.qseg(s, i));
        }
        p
    }

    /// The dictionary, or the host value that answers as one (a remote dictionary), at the end of the walk of the qualified name `s` over
    /// `n` of its keys (0: the base itself); an error that names the place when a name is not defined, an entry is missing, or the value
    /// is not a dictionary. A host value is read as `x@key` is: through the host (the host table of an embedder). The keys are read from
    /// the text of the name, as it is (nothing is made for them on the way: a read of `d.a` allocates nothing).
    fn qual_container(&mut self, s: SymId, base: SymId, n: usize, pending: &[(Value, Value, Value)]) -> Result<Value> {
        let mut cur = match self.lookup(base)? {
            // (a declared local that was never assigned holds its own name)
            Some(Value::Sym(t)) if t == base => None,
            v => v,
        }
        .ok_or_else(|| {
            #[cfg(feature = "diag")]
            let (b, full) = (self.qseg(s, 0), self.plain(s));
            Error::name(crate::dmsg!("undefined", "{} is not defined ({} means {}@\"{}\")", b, full, b, full.split('.').nth(1).unwrap_or("")))
        })?;
        for i in 0..=n {
            match &cur {
                // (an array of the host, a tensor, is not a dictionary: `l.a` on one is the error it is on a native list)
                #[cfg(feature = "host")]
                Value::Ext(e) if e.0.host_shape().is_some() => return Err(self.not_a_dict(s, i, &cur)),
                Value::Dict(_) | Value::Ext(_) if i == n => return Ok(cur),
                Value::Dict(d) => {
                    let next = d.borrow().get_str(self.qseg(s, i + 1)).cloned();
                    cur = next.ok_or_else(|| self.no_entry(s, i))?;
                }
                Value::Ext(host) => {
                    let key = Value::text(self.qseg(s, i + 1))?;
                    // Later targets can traverse a field assigned earlier in the same batch.
                    let staged = pending.iter().rev().find(|(dst, k, _)| {
                        matches!(dst, Value::Ext(e) if Rc::ptr_eq(e, host)) && crate::value::matches(k, &key)
                    });
                    cur = match staged {
                        Some((_, _, value)) => value.clone(),
                        None => {
                            let at = self.syms.intern("@");
                            self.dyad(at, cur, key)?
                        }
                    };
                }
                other => return Err(self.not_a_dict(s, i, other)),
            }
        }
        Err(Error::internal("qualified name"))
    }

    #[cfg_attr(not(feature = "diag"), allow(unused_variables))]
    fn no_entry(&self, s: SymId, i: usize) -> Error {
        Error::name(crate::dmsg!("no such entry", "{} has no entry \"{}\"", self.qual_path(s, i), self.qseg(s, i + 1)))
    }

    /// The value of `a.b.c`.
    #[inline(never)]
    fn qual_get(&mut self, s: SymId, base: SymId) -> Result<Value> {
        let n = self.syms.qual_keys(s) - 1;
        match self.qual_container(s, base, n, &[])? {
            Value::Dict(d) => {
                let v = d.borrow().get_str(self.qseg(s, n + 1)).cloned();
                v.ok_or_else(|| self.no_entry(s, n))
            }
            host => {
                let at = self.syms.intern("@");
                let key = Value::text(self.qseg(s, n + 1))?;
                self.dyad(at, host, key)
            }
        }
    }

    /// `a.b::v`: the entry `b` of the dictionary `a` is set (a new key is added); `a.b.c::v` needs `a.b` to be there. A host value takes
    /// the pair as `a,[key value]` does.
    #[inline(never)]
    fn qual_set(&mut self, s: SymId, base: SymId, v: Value, batch: Option<&mut BindingBatch>) -> Result<()> {
        let n = self.syms.qual_keys(s) - 1;
        let key = Value::text(self.qseg(s, n + 1))?;
        let pending = batch.as_ref().map_or(&[][..], |b| b.host.as_slice());
        let d = match self.qual_container(s, base, n, pending)? {
            Value::Dict(d) => d,
            host => {
                // An external dictionary controls its own writes. Delay them until all
                // interpreter-owned destinations have been validated.
                return match batch {
                    Some(b) => try_push(&mut b.host, (host, key, v)),
                    None => self.set_host_field(host, key, v),
                };
            }
        };
        let mut fields = d.borrow_mut();
        if fields.is_readonly() {
            let e = Error::typ(crate::dmsg!("read-only dictionary", "cannot assign {}: {} is read-only (it is a module)", self.plain(s), self.qual_path(s, n)));
            #[cfg(feature = "diag")]
            let e = e.with_hint("copy it with  e:::{};e::e,m  or change the module's file");
            return Err(e);
        }
        if let Some(b) = batch {
            let old = fields.get(&key).cloned();
            fields.set(key.clone(), v)?;
            b.prior.push(PriorBinding::Field(d.clone(), key, old));
            Ok(())
        } else {
            fields.set(key, v)
        }
    }

    fn set_host_field(&mut self, host: Value, key: Value, v: Value) -> Result<()> {
        let comma = self.syms.intern(",");
        let pair = Value::from_items(alloc::vec![key, v])?;
        self.dyad(comma, host, pair).map(|_| ())
    }

    /// Assign interpreter-owned destinations as one unit. Host callbacks run only
    /// after local validation; an external service owns any effects of its callbacks.
    pub fn assign_many(&mut self, pairs: impl ExactSizeIterator<Item = (SymId, Value)>) -> Result<()> {
        let mut batch = BindingBatch { prior: try_vec(pairs.len())?, host: Vec::new() };
        let exports = self.exports.len();
        let journal = self.journal.as_ref().map_or(0, |j| j.old.len());
        let result = (|| {
            for (name, value) in pairs {
                if let Some(e) = crate::value::take_deferred() {
                    return Err(e);
                }
                self.assign_recorded(name, value, Some(&mut batch))?;
            }
            for (host, key, value) in batch.host.drain(..) {
                self.set_host_field(host, key, value)?;
            }
            Ok(())
        })();
        if result.is_err() {
            for prior in batch.prior.into_iter().rev() {
                match prior {
                    PriorBinding::Slot(i, old) => self.slots[i].1 = old,
                    PriorBinding::AddedSlot(i, s) => {
                        self.slots.remove(i);
                        if let Some(frame) = self.frames.last_mut() { frame.len -= 1; }
                        self.shadow[s.0 as usize] -= 1;
                    }
                    PriorBinding::Global(s, old, scope) => {
                        if let Some(v) = self.globals.get_mut(s.0 as usize) { *v = old; }
                        if let Some(sc) = self.gscope.get_mut(s.0 as usize) { *sc = scope; }
                    }
                    PriorBinding::Module(i, s, old, classic) => {
                        let m = &mut self.modules[i];
                        if let Ok(j) = m.vars.binary_search_by_key(&s, |v| v.0) {
                            if let Some(v) = old { m.vars[j].1 = v; } else { m.vars.remove(j); }
                        }
                        m.classic = classic;
                    }
                    PriorBinding::Field(dict, key, old) => {
                        // A recorded update replaces an existing value or removes a newly
                        // inserted key. Neither operation allocates.
                        let mut d = dict.borrow_mut();
                        if let Some(v) = old { d.set(key, v)?; } else { d.remove(&key)?; }
                    }
                }
            }
            self.exports.truncate(exports);
            if let Some(j) = &mut self.journal { j.old.truncate(journal); }
            self.generation = self.generation.wrapping_add(1);
        }
        result
    }

    fn assign_global_slot(&mut self, s: SymId, v: Value, private: bool, batch: Option<&mut BindingBatch>) -> Result<()> {
        if private {
            if let (Some(b), Some(i)) = (batch, self.mslot(self.cur_mod)) {
                let m = self.modules.get(i).ok_or_else(|| Error::system("the module this function belongs to was let go"))?;
                let old = m.vars.binary_search_by_key(&s, |e| e.0).ok().map(|j| m.vars[j].1.clone());
                b.prior.push(PriorBinding::Module(i, s, old, m.classic));
            }
            return self.module_set(self.cur_mod, s, v);
        }
        let i = s.0 as usize;
        if let Some(b) = batch {
            let old = self.globals.get(i).cloned().flatten();
            b.prior.push(PriorBinding::Global(s, old, self.gscope.get(i).copied().unwrap_or(0)));
        }
        if self.has_global(s) && self.journal.is_none() {
            self.globals[i] = Some(v);
            return Ok(());
        }
        self.try_set_global(s, v)
    }

    /// `name::value` (KlongPy `KlongContext.__setitem__`): assign where the name lives; a new
    /// name is created in the innermost frame.
    /// Bind `s` strictly in the current function's top frame (for `:=`), never mutating globals or outer frames.
    /// At top level (outside any function), binds as a normal global.
    pub fn assign_local(&mut self, s: SymId, v: Value) -> Result<()> {
        if let Some(base) = self.syms.qual_base(s) {
            return self.qual_set(s, base, v, None);
        }
        if !self.in_fn() {
            return self.assign_global_slot(s, v, self.module_private_global(s), None);
        }
        let i = s.0 as usize;
        self.grow_shadow(i)?;
        if let Some(n) = self.frames.len().checked_sub(1) {
            let r = self.frame_range(n);
            let end = r.end;
            for (k, slot) in self.slots[r].iter_mut() {
                if *k == s {
                    *slot = Some(v);
                    return Ok(());
                }
            }
            self.slots.try_reserve(1).map_err(|_| Error::memory())?;
            self.slots.insert(end, (s, Some(v)));
            self.frames[n].len += 1;
            self.shadow[i] += 1;
        }
        Ok(())
    }

    pub fn assign(&mut self, s: SymId, v: Value) -> Result<()> {
        self.assign_recorded(s, v, None)
    }

    fn assign_recorded(&mut self, s: SymId, v: Value, batch: Option<&mut BindingBatch>) -> Result<()> {
        if let Some(base) = self.syms.qual_base(s) {
            return self.qual_set(s, base, v, batch);
        }
        if !sym::is_arg(s) {
            if let Some(index) = self.local_slot(s) {
                let slot = &mut self.slots[index].1;
                if let Some(b) = batch { b.prior.push(PriorBinding::Slot(index, slot.take())); }
                *slot = Some(v);
                return Ok(());
            }
            if self.cur_mod == 0 {
                // A function writes the classic module binding it would read.
                // Top-level assignment still defines a name in its current scope.
                let target = if self.scopes.len() > 1 && self.in_fn() {
                    self.resolve_global(s)
                } else {
                    self.has_global(s).then_some(s)
                };
                if let Some(target) = target {
                    return self.assign_global_slot(target, v, false, batch);
                }
            } else {
                if let Some((target, _)) = self.module_binding(s) {
                    if target == s || self.in_fn() {
                        return self.assign_global_slot(target, v, true, batch);
                    }
                }
                if self.syms.name(s).starts_with('.') && self.has_global(s) {
                    return self.assign_global_slot(s, v, false, batch);
                }
            }
        }
        // x, y and z are the arguments of the running function and are assignable like its
        // locals; they are always bound in its own frame
        if self.cfg.strict >= 1 && self.in_fn() && !sym::is_arg(s) {
            let n = self.syms.name(s);
            return Err(Error::name(crate::msg!("undefined variable: {}", n))
                .with_hint(crate::msg!("declare it as a local in the parameter list, {{[{}]; ...}}, or define the global before the function is called", n)));
        }
        if !self.in_fn() {
            return self.assign_global_slot(s, v, self.module_private_global(s), batch);
        }
        let i = s.0 as usize;
        self.grow_shadow(i)?;
        if let Some(n) = self.frames.len().checked_sub(1) {
            let r = self.frame_range(n);
            let end = r.end;
            let start = r.start;
            for (j, (k, slot)) in self.slots[r].iter_mut().enumerate() {
                if *k == s {
                    if let Some(b) = batch { b.prior.push(PriorBinding::Slot(start + j, slot.take())); }
                    *slot = Some(v);
                    return Ok(());
                }
            }
            self.slots.try_reserve(1).map_err(|_| Error::memory())?;
            // (past the frame there can be arguments on their way to a call, `a::1` written among them: they move up by one, and are
            // counted from the top by whoever made them)
            if let Some(b) = batch { b.prior.push(PriorBinding::AddedSlot(end, s)); }
            self.slots.insert(end, (s, Some(v)));
            self.frames[n].len += 1;
            self.shadow[i] += 1;
        }
        Ok(())
    }

    /// A name as the program wrote it (without the module a classic `.module` block added).
    #[cfg_attr(not(feature = "diag"), allow(dead_code))]
    fn plain(&self, s: SymId) -> &str {
        let n = self.syms.name(s);
        match n.find('`') {
            Some(i) => &n[..i],
            None => n,
        }
    }

    fn is_defined(&self, s: SymId) -> bool {
        self.local_slot(s).is_some()
            || if self.cur_mod == 0 { self.global_ref(s).is_some() } else { self.module_var(s).is_some() }
            // (a qualified name is looked up when it is used, and says what is missing then)
            || self.syms.qual_base(s).is_some()
    }

    /// The value of a name that is not defined.
    #[inline(never)]
    fn undefined(&mut self, s: SymId) -> Result<Value> {
        #[cfg(feature = "kgpy-only")]
        if let Some(e) = self.needs_kgpy(s) {
            if self.cfg.strict == 2 || (self.cfg.strict == 1 && self.in_fn()) {
                return Err(e);
            }
        }
        let level = self.cfg.strict;
        if level == 2 || (level == 1 && self.in_fn()) {
            let e = Error::name(crate::msg!("undefined: {}", self.syms.name(s)));
            #[cfg(feature = "diag")]
            if level == 2 {
                if let Some(h) = self.did_you_mean(s) {
                    return Err(e.with_hint(h));
                }
            }
            return Err(e);
        }
        Ok(Value::Sym(s))
    }

    /// The error for a system function that only the Python-hosted command has (`Interp::kgpy_only`).
    #[cfg(feature = "kgpy-only")]
    #[cold]
    fn needs_kgpy(&self, s: SymId) -> Option<Error> {
        let name = self.syms.name(s);
        if self.kgpy_only.is_some_and(|f| f(name)) {
            return Some(Error::name(crate::msg!("{} needs kgpy (the Python-hosted command)", name)));
        }
        None
    }

    /// The hint for an undefined name: the defined name closest to it, when one is (KlongPy `_did_you_mean`: difflib's ratio, at least 0.7).
    #[cfg(feature = "diag")]
    #[cold]
    fn did_you_mean(&self, s: SymId) -> Option<String> {
        fn matches(a: &[char], b: &[char]) -> usize {
            // difflib's gestalt matching: the longest common block, then what lies before it and after it
            if a.is_empty() || b.is_empty() {
                return 0;
            }
            let (mut best, mut bi, mut bj) = (0, 0, 0);
            for i in 0..a.len() {
                for j in 0..b.len() {
                    let mut k = 0;
                    while i + k < a.len() && j + k < b.len() && a[i + k] == b[j + k] {
                        k += 1;
                    }
                    if k > best {
                        best = k;
                        bi = i;
                        bj = j;
                    }
                }
            }
            if best == 0 {
                return 0;
            }
            best + matches(&a[..bi], &b[..bj]) + matches(&a[bi + best..], &b[bj + best..])
        }
        let name = self.plain(s);
        let mut want: Vec<char> = try_vec(name.len()).ok()?;
        for ch in name.chars() {
            try_push(&mut want, ch).ok()?;
        }
        let mut best: Option<(f64, String)> = None;
        // the defined names: the globals and the locals of the functions that are running
        let globals = self.globals.iter().enumerate().filter(|(_, slot)| slot.is_some()).map(|(i, _)| SymId(i as u32));
        let locals = (0..self.frames.len()).flat_map(|i| self.slots[self.frame_range(i)].iter().map(|(k, _)| *k));
        for id in globals.chain(locals) {
            let other = self.syms.name(id).split('`').next().unwrap_or("");
            if other == name || other.is_empty() {
                continue;
            }
            let mut cand: Vec<char> = try_vec(other.len()).ok()?;
            for ch in other.chars() {
                try_push(&mut cand, ch).ok()?;
            }
            let r = 2.0 * matches(&want, &cand) as f64 / (want.len() + cand.len()) as f64;
            if r >= 0.7 {
                // (the highest ratio; among equals the greater name, as `heapq.nlargest` on (ratio, name) gives)
                let better = match &best {
                    None => true,
                    Some((br, bn)) => r > *br || (r == *br && other > bn.as_str()),
                };
                if better {
                    let s = crate::value::try_str(other).ok()?;
                    best = Some((r, s));
                }
            }
        }
        best.map(|(_, n)| crate::msg!("did you mean {}?", n))
    }

    // ----- evaluation --------------------------------------------------------------------------

    // Isolate displacement of an old entry from the cache lookup and insertion logic.
    #[inline(always)]
    fn store_body_cache_entry(slot: &mut Option<(usize, NodeId, Value)>, entry: (usize, NodeId, Value)) {
        *slot = Some(entry);
    }

    /// A tree node as a value in function position: a leaf is its value, a name is the symbol,
    /// anything else is the node itself.
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_node_value")]
    fn node_value(&self, tree: &Rc<Tree>, id: NodeId) -> Value {
        match tree.node(id) {
            Node::Lit(v) => v.clone(),
            Node::Sym(s) | Node::QSym(s) => Value::Sym(*s),
            Node::OpVal { op, .. } => Value::Prim(*op),
            _ => {
                let key = Rc::as_ptr(tree) as usize;
                if let Ok(mut c) = self.body_cache.try_borrow_mut() {
                    if let Some((_, _, v)) = c.iter().flatten().find(|(t, n, _)| *t == key && *n == id) {
                        return v.clone();
                    }
                    let v = Value::Fn(Rc::new(Func::code(tree.clone(), id)));
                    let k = self.body_next.get() as usize % 8;
                    self.body_next.set(self.body_next.get().wrapping_add(1));
                    Self::store_body_cache_entry(&mut c[k], (key, id, v.clone()));
                    return v;
                }
                Value::Fn(Rc::new(Func::code(tree.clone(), id)))
            }
        }
    }

    /// The value of a function literal: in a program that is being loaded, where its text is (`Func::Lazy`), when it is long enough for that to
    /// be less than its tree; otherwise the tree.
    #[inline]
    fn lazy_literal(tree: &Tree, id: NodeId) -> Option<(&Rc<crate::value::LazyCtx>, &Rc<crate::error::Source>, u32, u32, u8)> {
        if let (Some(ctx), Some(src), Node::Fn { a, arity, has_args: false, call: false, .. }) = (&tree.lazy, &tree.source, tree.node(id)) {
            if let Some((s, e)) = tree.span(id) {
                let has_params = matches!(tree.node(*a), Node::Body { has_params: true, .. });
                // (a function defined with named parameters, f(a;b)::{...}, has them from the definition, which is not in the text of the literal)
                if e - s >= LAZY_MIN && Tree::is_real(*a) && !has_params {
                    return Some((ctx, src, s, e, *arity));
                }
            }
        }
        None
    }

    #[inline(never)]
    fn literal_value(&self, tree: &Rc<Tree>, id: NodeId) -> Value {
        if matches!(tree.node(id), Node::Fn { has_args: false, .. }) {
            if let Some(callback) = self.current_callback_scope() {
                return Value::Fn(Rc::new(Func::Code { tree: tree.clone(), node: id, callback: Some(callback) }));
            }
        }
        if let Some((ctx, src, start, end, arity)) = Self::lazy_literal(tree, id) {
            return Value::Fn(Rc::new(Func::Lazy(crate::value::Lazy { source: src.clone(), start, end, ctx: ctx.clone(), arity, kgfn: tree.is_kgfn(id), has_params: false })));
        }
        Value::Fn(Rc::new(Func::code(tree.clone(), id)))
    }

    fn current_callback_scope(&self) -> Option<CallbackScope> {
        let (frame, author) = self.frames.iter().enumerate().next_back()?;
        Some(CallbackScope { frame, stamp: author.stamp, base: self.lex_base })
    }

    fn callback_base(&self, callback: Option<CallbackScope>) -> usize {
        match callback {
            Some(scope) if self.frames.get(scope.frame).is_some_and(|f| f.stamp == scope.stamp) => scope.base,
            _ => self.lex_base,
        }
    }

    /// What `resolve` makes of a function kept as text: its body, parsed now, and its arity (apart, so that the frame of `resolve`, which is
    /// on the way of every recursion, is the one it was).
    #[inline(never)]
    fn lazy_next(&mut self, l: &crate::value::Lazy) -> Result<Option<(Value, u8)>> {
        let (t, n) = self.materialize(l)?;
        Ok(match t.node(n) {
            Node::Fn { a, arity: fa, has_args: false, .. } => Some((self.node_value(&t, *a), *fa)),
            _ => None,
        })
    }

    /// Save `(cur_mod, module, mod_classic)` on module boundary transition; O(1) no-op when `new_mod == self.cur_mod`.
    #[inline(always)]
    pub(super) fn enter_mod(&mut self, new_mod: u16) -> Option<(u16, Option<String>, Option<String>)> {
        if new_mod == self.cur_mod {
            return None;
        }
        let prev_mod = core::mem::replace(&mut self.cur_mod, new_mod);
        Some((prev_mod, self.module.take(), self.mod_classic.take()))
    }

    /// Restore `(cur_mod, module, mod_classic)` saved by `enter_mod`.
    #[inline(always)]
    pub(super) fn leave_mod(&mut self, saved: Option<(u16, Option<String>, Option<String>)>) {
        if let Some((prev_mod, prev_module, prev_classic)) = saved {
            self.cur_mod = prev_mod;
            self.module = prev_module;
            self.mod_classic = prev_classic;
        }
    }

    /// `run_fn` of a function kept as text (apart for the same reason).
    #[inline(never)]
    fn run_lazy(&mut self, l: &crate::value::Lazy, f: &Value, n: usize) -> Result<Value> {
        let (tree, node) = match self.materialize(l) {
            Ok(t) => t,
            Err(e) => {
                self.drop_args(n);
                return Err(e);
            }
        };
        let saved = self.enter_mod(tree.module.get());
        let r = match self.open_fn_frame(n, f.clone(), &[]) {
            Ok(()) => {
                let r = self.eval(&tree, node, true);
                self.pop_frame();
                r
            }
            Err(e) => Err(e),
        };
        self.leave_mod(saved);
        r
    }

    /// The tree of a function kept as text: parsed from its text in the module and strict level it was, or the one parsed lately. It
    /// is let go at the end of the program (`release_caches`).
    #[inline(never)]
    fn materialize(&mut self, l: &crate::value::Lazy) -> Result<(Rc<Tree>, NodeId)> {
        let key = (Rc::as_ptr(&l.source) as usize, l.start);
        if let Ok(mut c) = self.lazy_cache.try_borrow_mut() {
            if let Some(i) = c.iter().position(|(p, s, _, _, _)| (*p, *s) == key) {
                // (the newest last: what is let go to make room is what was used longest ago)
                let e = c.remove(i);
                let r = (e.2.clone(), e.3);
                c.push(e);
                return Ok(r);
            }
        }
        let stack = self.stack();
        let next_mod = crate::value::try_opt_str(l.ctx.module.as_deref())?;
        let saved = core::mem::replace(&mut self.module, next_mod);
        let mut window = (l.end - l.start) as usize + 1;
        let r = parse::parse_next(&l.source, l.start as usize, l.end as usize, &mut window, None, &mut self.syms, &mut self.module, l.ctx.strict, self.cfg.max_depth, stack);
        self.module = saved;
        let next = r?;
        let Some(p) = next.parsed else { return Err(Error::syntax("a function kept as text did not parse again")) };
        p.tree.module.set(l.ctx.mid);
        let node = p.stmts[0];
        if let Ok(mut c) = self.lazy_cache.try_borrow_mut() {
            // (about what the tree holds: a node and its span, the ids of its calls)
            let bytes = p.tree.nodes.len() * 40 + p.tree.extra.len() * 4 + 64;
            let reserved = if c.len() == c.capacity() {
                let _tag = crate::htag::Scope::new(crate::htag::TREE);
                c.try_reserve(1).is_ok()
            } else {
                true
            };
            if reserved {
                c.push((key.0, key.1, p.tree.clone(), node, bytes));
                let (mut n, mut b, mut ev) = self.lazy_stats.get();
                n += 1;
                b += bytes as u64;
                while c.len() > LAZY_ENTRIES || (c.len() > 1 && c.iter().map(|e| e.4).sum::<usize>() > LAZY_BUDGET) {
                    c.remove(0);
                    ev += 1;
                }
                self.lazy_stats.set((n, b, ev));
            }
        }
        Ok((p.tree, node))
    }

    /// KlongPy `isinstance(v, (KGFn, KGLambda))`.
    fn is_fn_value(v: &Value) -> bool {
        match v {
            Value::Fn(f) => match &**f {
                Func::Code { tree, node, .. } => tree.is_kgfn(*node),
                Func::Lazy(l) => l.kgfn,
                _ => true,
            },
            _ => false,
        }
    }

    /// Let go of what the evaluator keeps for speed: the recent function bodies (each holds its whole parse tree
    /// alive, so the tree of a library that was loaded and dropped stays) and the pool of argument layers.
    /// (parses, bytes of trees parsed, evictions) of the functions kept as text since the start.
    pub fn lazy_stats(&self) -> (u64, u64, u64) {
        self.lazy_stats.get()
    }

    /// Let go of the functions kept as text that were parsed lately (the library that was dropped holds nothing, then).
    pub fn release_lazy(&mut self) {
        if let Ok(mut c) = self.lazy_cache.try_borrow_mut() {
            *c = Vec::new();
        }
    }

    pub fn release_caches(&mut self) {
        if let Ok(mut c) = self.body_cache.try_borrow_mut() {
            *c = [None, None, None, None, None, None, None, None];
        }
        // the functions kept as text that were parsed lately stay for the next program, within a budget of bytes, unless memory is short
        // (a call of the management library a second would otherwise parse what it uses every time: 13 ms of a call of 23 on the boards)
        if self.cfg.mem_probe.is_some_and(|f| f()) {
            if let Ok(mut c) = self.lazy_cache.try_borrow_mut() {
                *c = Vec::new();
            }
        }
        self.layer_pool.clear();
        self.layer_pool.shrink_to_fit();
        if self.frames.is_empty() {
            self.frames = Vec::new();
            if self.slots.is_empty() {
                self.slots = Vec::new();
            }
        }
        // the tables indexed by symbol grow by doubling while a library loads: what a table has beyond its symbols is kept for nothing
        // (and the block it grew into is the last, the one that stays)
        compact(&mut self.globals);
        compact(&mut self.gscope);
        compact(&mut self.link);
        self.syms.shrink();
    }

    /// KlongPy `_CALLABLE`: what a call may be made on.
    fn is_callable(v: &Value) -> bool {
        matches!(v, Value::Fn(_) | Value::Prim(_))
    }

    /// KlongPy `_names_function`: `v`, the value found for the name `name` being called, is a symbol that
    /// leads to a function or to nothing defined (a call through a variable holding a symbol: the call then
    /// fails as an undefined function, as it always has). False for any other value, and for a symbol
    /// that names itself (what an undefined name is at strict level 0).
    #[inline(never)]
    fn names_function(&mut self, v: &Value, name: SymId) -> Result<bool> {
        let mut seen = [name; 4];
        let mut n = 1;
        let mut v = v.clone();
        for _ in 0..3 {
            let s = match v {
                Value::Sym(s) if !sym::is_arg(s) && !seen[..n].contains(&s) => s,
                _ => return Ok(false),
            };
            seen[n] = s;
            n += 1;
            match self.lookup(s)? {
                // (an undefined name is its own symbol at strict level 0, which names nothing)
                None if self.cfg.strict == 0 => v = Value::Sym(s),
                None => return Ok(true),
                Some(w) => {
                    if Self::is_callable(&w) {
                        return Ok(true);
                    }
                    v = w;
                }
            }
        }
        Ok(false)
    }

    /// KlongPy `_not_a_function`: the error for a call of `name`, whose value is not a function.
    #[inline(never)]
    #[cold]
    fn not_a_function(&self, name: SymId, v: &Value) -> Error {
        let shown = self.syms.name(name).split('`').next().unwrap_or("");
        let what = match v {
            Value::Int(_) => crate::msg!("an integer"),
            #[cfg(feature = "bigint")]
            Value::Big(_) => crate::msg!("an integer"),
            Value::Flt(x) if !x.is_finite() => crate::msg!(":undefined"),
            Value::Flt(_) => crate::msg!("a float"),
            Value::Char(_) => crate::msg!("a char"),
            Value::Sym(_) => crate::msg!("a symbol"),
            Value::Undefined => crate::msg!(":undefined"),
            Value::Str(_) => crate::msg!("a string"),
            Value::Dict(_) => crate::msg!("a dict"),
            #[cfg(feature = "host")]
            Value::Ext(e) if e.0.host_shape().is_some_and(|d| !d.is_empty()) => {
                let d = e.0.host_shape().unwrap_or_default();
                Self::list_kind(d.len(), d[0] as usize, &d[1..])
            }
            Value::Ext(_) => crate::msg!("a channel"),
            Value::Fn(_) | Value::Prim(_) => crate::msg!("a function"),
            Value::Ints(a) => Self::list_kind(a.rank(), a.len(), a.row_dims()),
            Value::Flts(a) => Self::list_kind(a.rank(), a.len(), a.row_dims()),
            Value::List(l) => Self::list_kind(1, l.len(), &[]),
        };
        let mut hint = String::from("a function is written {...}");
        #[cfg(feature = "host")]
        let hosted = matches!(v, Value::Ext(e) if e.0.host_shape().is_some_and(|d| !d.is_empty()));
        #[cfg(not(feature = "host"))]
        let hosted = false;
        if hosted || matches!(v, Value::Ints(_) | Value::Flts(_) | Value::List(_) | Value::Str(_) | Value::Dict(_)) {
            hint.push_str(&crate::msg!("; to index, write {}@i", shown));
        }
        Error::typ(crate::msg!("cannot call {}: it is {}, not a function", shown, what)).with_hint(hint)
    }

    fn list_kind(rank: usize, len: usize, row: &[u32]) -> String {
        if rank <= 1 {
            return if len == 0 { crate::msg!("an empty list") } else { crate::msg!("a list of {}", len) };
        }
        let mut dims = crate::msg!("{}", len);
        for d in row {
            dims.push_str(&crate::msg!("x{}", d));
        }
        if rank == 2 { crate::msg!("a {} matrix", dims) } else { crate::msg!("a {} array", dims) }
    }

    /// Evaluate a node. With `call` set, a function node is invoked (KlongPy `call`); without
    /// it a function literal or projection is the value (`eval`).
    #[inline(always)]
    pub fn eval(&mut self, tree: &Rc<Tree>, id: NodeId, call: bool) -> Result<Value> {
        self.eval_value(tree, id, call, false)
    }

    // An unoptimized host caller may evaluate several operands. Keeping the
    // evaluator's temporaries in their own frame lets those calls reuse it.
    #[cfg_attr(all(feature = "std", debug_assertions), inline(never))]
    #[cfg_attr(not(all(feature = "std", debug_assertions)), inline(always))]
    fn eval_value(&mut self, tree: &Rc<Tree>, id: NodeId, call: bool, forward_float: bool) -> Result<Value> {
        self.eval_with(tree, id, forward_float, |ip| ip.eval_node(tree, id, call))
    }

    #[inline(always)]
    fn eval_with(&mut self, tree: &Rc<Tree>, id: NodeId, _forward_float: bool, evaluate: impl FnOnce(&mut Self) -> Result<Value>) -> Result<Value> {
        if !Tree::is_real(id) {
            return Err(Error::syntax("missing operand"));
        }
        self.depth += 1;
        if self.depth > self.max_depth_seen {
            self.max_depth_seen = self.depth;
        }
        if self.depth > self.cfg.max_depth {
            self.depth -= 1;
            return Err(Error::range("expression nested too deeply").with_hint("the evaluation depth limit was reached"));
        }
        if let Err(e) = self.check_stack() {
            self.depth -= 1;
            return Err(e);
        }
        let mut r = evaluate(self);
        self.depth -= 1;
        // a failure met where no error could be returned (value.rs, `defer_memory`)
        if let Some(e) = crate::value::take_deferred() {
            if r.is_ok() {
                r = Err(e);
            }
        }
        match r {
            Ok(v) => {
                #[cfg(feature = "host")]
                if self.post {
                    if self.adopt.is_some() && matches!(v, Value::Ints(_) | Value::Flts(_)) {
                        return Ok(self.adopted(v));
                    }
                    // (a vector that is read from a variable or written in the program is not looked at again: what made it was rounded)
                    if self.f32_floats && ((!_forward_float && matches!(v, Value::Flt(_))) || (matches!(v, Value::Flts(_)) && !matches!(tree.node(id), Node::Sym(_) | Node::Lit(_)))) {
                        return Ok(Self::rounded_f32(v));
                    }
                }
                Ok(v)
            }
            Err(mut e) => {
                if e.span.is_none() {
                    if let Some(sp) = tree.span(id) {
                        e.span = Some(sp);
                        e.source = tree.source.clone();
                    }
                } else if matches!(tree.node(id), Node::Fn { .. } | Node::Adv { .. }) {
                    if let (Some(src), Some(sp)) = (tree.source.as_ref(), tree.span(id)) {
                        e.push_trace(Rc::clone(src), sp);
                    }
                }
                Err(e)
            }
        }
    }

    /// `eval` for an operand or an argument: a literal or a name is read without the bookkeeping of `eval` (depth, stack, deferred failures and
    /// the span of an error), which a leaf needs none of once the deepest evaluation and the deepest stack so far are recorded; anything else,
    /// and every failure, goes through `eval`.
    #[cfg(feature = "speed")]
    #[inline(always)]
    fn eval_op(&mut self, tree: &Rc<Tree>, id: NodeId, call: bool) -> Result<Value> {
        eval_operand_leaf!(self, tree, id, call)
    }

    /// An arithmetic or comparison dyad whose operands are literals and names holding numbers, such as `x<2` and `n-1`: its value without the
    /// evaluation of the node (nothing it would record is new: the operands are read one level deeper than the node and far enough from the
    /// deepest stack so far for the frames of the node to be within it); `None`, with nothing done that matters, for anything else.
    #[cfg(feature = "speed")]
    #[inline(never)]
    fn leaf_dyad(&mut self, tree: &Rc<Tree>, op: SymId, l: NodeId, r: NodeId) -> Option<Value> {
        if self.depth + 1 >= self.max_depth_seen
            || self.depth + 1 >= self.cfg.max_depth
            || self.stack_base.abs_diff(stack_here()) + 1024 > self.checked_stack_window()
        {
            return None;
        }
        let def = ops::by_id(op)?;
        def.atomic?;
        let y = self.leaf_number(tree, r)?;
        let x = self.leaf_number(tree, l)?;
        let v = ops::scalar_pair(def.atomic, &x, &y);
        // (both are numbers: nothing to release)
        core::mem::forget(x);
        core::mem::forget(y);
        v
    }

    #[cfg(feature = "speed")]
    #[inline(always)]
    fn leaf_number(&mut self, tree: &Rc<Tree>, id: NodeId) -> Option<Value> {
        if !Tree::is_real(id) {
            return None;
        }
        match tree.node(id) {
            Node::Lit(v @ (Value::Int(_) | Value::Flt(_))) => Some(v.dup()),
            Node::Sym(s) => match self.lookup(*s) {
                Ok(Some(v @ (Value::Int(_) | Value::Flt(_)))) => Some(v),
                _ => None,
            },
            _ => None,
        }
    }

    #[cfg(not(feature = "speed"))]
    #[inline(always)]
    fn eval_op(&mut self, tree: &Rc<Tree>, id: NodeId, call: bool) -> Result<Value> {
        self.eval(tree, id, call)
    }

    /// HOST: `set_float_width(32)` computes floats as float32 does: a float atom is the float32 nearest to what the operation gave
    /// (the host's arrays are float32 and the same numbers must come out of both); 64 is the default and rounds nothing. A flat float
    /// vector that the host did not take over (`adopt`) is rounded too. Applies to what `eval` returns, so each operation of an
    /// expression is rounded, a literal as well.
    #[cfg(feature = "host")]
    pub fn set_float_width(&mut self, bits: u32) {
        self.f32_floats = bits == 32;
        self.post = self.f32_floats || self.adopt.is_some();
    }

    /// HOST: the embedder's takeover of numeric vectors (see `adopt`); `None` switches it off.
    #[cfg(feature = "host")]
    pub fn set_adopt(&mut self, h: Option<Rc<dyn Fn(&mut Interp, &Value) -> Option<Value>>>) {
        self.adopt = h;
        self.post = self.f32_floats || self.adopt.is_some();
    }

    #[cfg(feature = "host")]
    #[cold]
    #[inline(never)]
    fn rounded_f32(v: Value) -> Value {
        match v {
            Value::Flt(f) => Value::Flt(f as f32 as crate::value::Flt),
            // (a vector nobody else holds is rounded where it is)
            Value::Flts(mut a) => match Rc::get_mut(&mut a) {
                Some(arr) => {
                    arr.data.iter_mut().for_each(|x| *x = *x as f32 as crate::value::Flt);
                    Value::Flts(a)
                }
                None => match crate::value::rounded_f32(&a) {
                    Some(r) => Value::Flts(Rc::new(r)),
                    None => Value::Flts(a),
                },
            },
            v => v,
        }
    }

    #[cfg(feature = "host")]
    #[cold]
    #[inline(never)]
    fn adopted(&mut self, v: Value) -> Value {
        match self.adopt.clone() {
            Some(h) => h(self, &v).unwrap_or(v),
            None => v,
        }
    }

    #[inline(never)]
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_eval_node")]
    fn eval_node(&mut self, tree: &Rc<Tree>, id: NodeId, call: bool) -> Result<Value> {
        match tree.node(id) {
            Node::Lit(v) => Ok(v.dup()),
            Node::Sym(s) => match self.lookup(*s)? {
                Some(v) => Ok(v),
                None => self.undefined(*s),
            },
            Node::QSym(s) => self.quoted(*s),
            Node::OpVal { op, .. } => Ok(Value::Prim(*op)),
            Node::Monad { op, arg, missing } => self.eval_monad(tree, id, *op, *arg, *missing),
            Node::Dyad { op, l, r, missing } => {
                let (op, l, r, missing) = (*op, *l, *r, *missing);
                let res = self.eval_dyad::<false>(tree, id, op, l, r);
                if missing {
                    return res.map_err(|_| self.at_operator(tree, id, Error::syntax(crate::msg!("missing right operand for {}", self.syms.name(op)))));
                }
                res
            }
            Node::Fn { call: is_call, has_args, a, .. } => {
                // A call written with an empty argument, f(1;), is a projection, made now
                //. A callee that is not defined yet leaves the call as written:
                // it is looked up when the projection is completed.
                let now = call
                    || *is_call
                    || (*has_args
                        && match tree.node(*a) {
                            Node::Sym(s) => self.is_defined(*s),
                            _ => true,
                        });
                if now {
                    self.eval_call(tree, id)
                } else {
                    Ok(self.literal_value(tree, id))
                }
            }
            Node::Adv { .. } => self.eval_adv(tree, id),
            Node::Cond(c, t, e) => {
                let q = self.eval_op(tree, *c, true)?;
                self.eval_op(tree, if q.truthy() { *t } else { *e }, true)
            }
            Node::EList(r) => self.eval_elist(tree, *r),
            Node::EDict(r) => self.eval_edict(tree, *r),
            Node::DictLit(v) | Node::CopyList(v) => ops::deep_copy(v),
            Node::Seq(r) => self.eval_seq(tree, *r),
            Node::Body { stmts, .. } => self.eval_seq(tree, *stmts),
            Node::Destructure(_) => Err(Error::internal("a destructuring target was evaluated")),
        }
    }

    /// The arms of `eval_node` that are not on the way of a call, apart, so that its stack frame (one per
    /// level of Klong recursion, on a chip with a stack of tens of KB) is not made for them.
    #[inline(never)]
    fn eval_monad(&mut self, tree: &Rc<Tree>, id: NodeId, op: SymId, arg: NodeId, missing: bool) -> Result<Value> {
        let def = match ops::by_id(op) {
            Some(d) => d,
            // `˙` (Track) is the identity
            None if !missing && self.syms.name(op) == ops::TRACK => return self.eval(tree, arg, false),
            None => return Err(self.unknown_op(op)),
        };
        let f = def.monad.ok_or_else(|| self.unknown_op(op))?;
        let r = match self.eval_op(tree, arg, false) {
            Ok(x) => match &x {
                #[cfg(feature = "host")]
                Value::Ext(e) => match e.0.host_monad(self, def.glyph, &x) {
                    Some(r) => r,
                    None => f(self, x),
                },
                _ => f(self, x),
            }
            .map_err(|e| self.at_operator(tree, id, e)),
            Err(e) => Err(e),
        };
        if missing {
            return r.map_err(|_| self.at_operator(tree, id, Error::syntax(crate::msg!("missing operand for {}", self.syms.name(op)))));
        }
        r
    }

    /// HOST: `x\u{2207}f` takes its left operand as a name when it is one (the variable to perturb) and `f:>w` tells the host that
    /// the right operand was written as a name (`loss:>w` with a niladic `loss` differentiates with respect to `w`).
    #[cfg(feature = "host")]
    #[inline(never)]
    fn eval_gradient_dyad(&mut self, tree: &Rc<Tree>, id: NodeId, glyph: &str, l: NodeId, r: NodeId, y: Value) -> Result<Value> {
        let h = self.host_op.clone().ok_or_else(|| Error::internal("no host operator"))?;
        let res = if glyph == ":>" {
            let x = self.eval(tree, l, false)?;
            let named = match tree.node(r) {
                Node::Sym(s) => Value::Sym(*s),
                _ => Value::Undefined,
            };
            h(self, glyph, &[x, y, named])
        } else {
            let x = match tree.node(l) {
                Node::Sym(s) => Value::Sym(*s),
                _ => self.eval(tree, l, false)?,
            };
            h(self, glyph, &[x, y])
        };
        res.map_err(|e| self.at_operator(tree, id, e))
    }

    #[inline(never)]
    fn eval_elist(&mut self, tree: &Rc<Tree>, r: Range) -> Result<Value> {
        let mut out = try_vec(r.len as usize)?;
        for k in 0..r.len {
            let q = NodeId(tree.ids(r)[k as usize]);
            // (a function literal without parameters is a value here: [;{...}] is new, it has no classic meaning to keep)
            let pushed = self.eval(tree, q, !matches!(tree.node(q), Node::Fn { has_args: false, .. }))?;
            try_push(&mut out, pushed)?;
        }
        Value::from_items(out)
    }

    #[inline(never)]
    fn eval_edict(&mut self, tree: &Rc<Tree>, r: Range) -> Result<Value> {
        let mut d = Dict::default();
        let ids = tree.ids(r);
        let mut k = 0;
        while k + 1 < ids.len() {
            let key = self.eval(tree, NodeId(ids[k]), true)?;
            let vn = NodeId(ids[k + 1]);
            let val = self.eval(tree, vn, !matches!(tree.node(vn), Node::Fn { has_args: false, .. }))?;
            d.set(key, val)?;
            k += 2;
        }
        Ok(Value::dict(d))
    }

    #[inline(never)]
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_eval_seq")]
    fn eval_seq(&mut self, tree: &Rc<Tree>, r: Range) -> Result<Value> {
        let mut last = Value::empty();
        for k in 0..r.len {
            let q = NodeId(tree.ids(r)[k as usize]);
            #[cfg(feature = "host")]
            if k + 1 == r.len && self.forward_ipc_float(tree, q) {
                return self.eval_value(tree, q, true, true);
            }
            last = self.eval_op(tree, q, true)?;
        }
        Ok(last)
    }

    #[cfg(feature = "host")]
    fn forward_ipc_float(&self, tree: &Tree, id: NodeId) -> bool {
        self.ipc_float_reads && self.f32_floats && Tree::is_real(id) && matches!(tree.node(id), Node::Sym(_))
    }

    fn unknown_op(&self, op: SymId) -> Error {
        Error::syntax(crate::msg!("unknown operator {}", self.syms.name(op)))
    }

    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_op_def")]

    fn op_def(&self, op: SymId) -> Result<&'static ops::OpDef> {
        ops::by_id(op).ok_or_else(|| self.unknown_op(op))
    }

    pub fn monad(&mut self, op: SymId, x: Value) -> Result<Value> {
        if self.syms.name(op) == ops::TRACK {
            return Ok(x);
        }
        let def = self.op_def(op)?;
        let f = def.monad.ok_or_else(|| self.unknown_op(op))?;
        #[cfg(feature = "host")]
        if let Value::Ext(e) = &x {
            if let Some(r) = e.0.host_monad(self, def.glyph, &x) {
                return r;
            }
        }
        f(self, x)
    }

    pub fn dyad(&mut self, op: SymId, x: Value, y: Value) -> Result<Value> {
        let def = self.op_def(op)?;
        let f = def.dyad.ok_or_else(|| self.unknown_op(op))?;
        #[cfg(feature = "host")]
        if let Some(r) = self.host_numeric.as_ref().and_then(|h| h(def.glyph, &x, Some(&y))) {
            return r;
        }
        #[cfg(feature = "host")]
        if let Some(r) = self.ext_dyad(def.glyph, &x, &y) {
            return r;
        }
        f(self, x, y)
    }

    /// HOST: offer a dyad to the host object among its operands, if any.
    #[cfg(feature = "host")]
    #[inline]
    fn ext_dyad(&mut self, glyph: &str, x: &Value, y: &Value) -> Option<Result<Value>> {
        if let Value::Ext(e) = x {
            return e.0.host_dyad(self, glyph, x, y);
        }
        if let Value::Ext(e) = y {
            if matches!(glyph, "@" | ":@") && matches!(x, Value::Fn(_) | Value::Sym(_)) {
                return Some(self.apply_at(x, y.clone()));
            }
            return e.0.host_dyad(self, glyph, x, y);
        }
        None
    }

    /// `l::r`: the right side is evaluated, then bound to the name or names of the left.
    #[cfg(any(feature = "speed", feature = "heap-tags"))]
    #[inline(never)]
    fn eval_define(&mut self, tree: &Rc<Tree>, id: NodeId, l: NodeId, r: NodeId) -> Result<Value> {
        let nothing = !Tree::is_real(r);
        #[cfg(feature = "speed")]
        if !nothing {
            if let Some(v) = self.collection_assign(tree, id, l, r) {
                return v;
            }
        }
        let y = if nothing {
            Value::Undefined
        } else {
            // A source-backed global function outlives its transient parse. Place its retained
            // function object with the global table so it cannot pin the parse's free space.
            #[cfg(feature = "heap-tags")]
            let _tag = if Tree::is_real(l)
                && matches!(tree.node(l), Node::Sym(s) | Node::QSym(s)
                    if !self.in_fn() && self.syms.qual_base(*s).is_none() && !self.module_private_global(*s))
                && Self::lazy_literal(tree, r).is_some()
            {
                Some(crate::htag::Scope::new(crate::htag::GLOBALS))
            } else {
                None
            };
            self.eval_op(tree, r, false)?
        };
        let v = self.define(tree, l, y).map_err(|e| self.at_operator(tree, id, e));
        if nothing {
            self.void = true;
        }
        v
    }

    #[inline(never)]
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_eval_dyad")]
    fn eval_dyad<const SUM_PRODUCT: bool>(&mut self, tree: &Rc<Tree>, id: NodeId, op: SymId, l: NodeId, r: NodeId) -> Result<Value> {
        let def = self.op_def(op)?;
        let f = def.dyad.ok_or_else(|| self.unknown_op(op))?;
        if def.glyph == "&&" {
            let x = self.eval_op(tree, l, false)?;
            if matches!(x, Value::Undefined) || !x.truthy() {
                return Ok(Value::Int(0));
            }
            let y = if Tree::is_real(r) { self.eval_op(tree, r, false)? } else { Value::Undefined };
            return Ok(Value::Int(if !matches!(y, Value::Undefined) && y.truthy() { 1 } else { 0 }));
        }
        if def.glyph == "||" {
            let x = self.eval_op(tree, l, false)?;
            if !matches!(x, Value::Undefined) && x.truthy() {
                return Ok(Value::Int(1));
            }
            let y = if Tree::is_real(r) { self.eval_op(tree, r, false)? } else { Value::Undefined };
            return Ok(Value::Int(if !matches!(y, Value::Undefined) && y.truthy() { 1 } else { 0 }));
        }
        if def.glyph == ":<" {
            let nothing = !Tree::is_real(r);
            let y = if nothing { Value::Undefined } else { self.eval_op(tree, r, false)? };
            let res = self.define_local(tree, l, y).map_err(|e| self.at_operator(tree, id, e));
            if nothing {
                self.void = true;
            }
            return res;
        }
        #[cfg(any(feature = "speed", feature = "heap-tags"))]
        if def.glyph == "::" {
            return self.eval_define(tree, id, l, r);
        }
        // In legacy mode a missing right operand is read as undefined.
        let nothing = !Tree::is_real(r);
        eval_dyad_operands!(
            right y = self.eval_op(tree, r, false),
            missing nothing => Value::Undefined,
            after_right {
                #[cfg(not(any(feature = "speed", feature = "heap-tags")))]
                if def.glyph == "::" {
                    let result = self.define(tree, l, y).map_err(|e| self.at_operator(tree, id, e));
                    if nothing {
                        self.void = true;
                    }
                    return result;
                }
                #[cfg(feature = "host")]
                if self.host_op.is_some() && matches!(def.glyph, "\u{2207}" | ":>") {
                    return self.eval_gradient_dyad(tree, id, def.glyph, l, r, y);
                }
            },
            left x = self.eval_op(tree, l, false),
            apply {
                #[cfg(feature = "host")]
                if let Some(r) = self.host_numeric.as_ref().and_then(|h| h(def.glyph, &x, Some(&y))) {
                    return r.map_err(|e| self.at_operator(tree, id, e));
                }
                #[cfg(feature = "speed")]
                if SUM_PRODUCT {
                    // A provider may want to adopt the intermediate array or handle +/ itself.
                    #[cfg(feature = "host")]
                    let native = !self.post && self.host_numeric.is_none();
                    #[cfg(not(feature = "host"))]
                    let native = true;
                    if let (true, Value::Flts(a), Value::Flts(b)) = (native, &x, &y) {
                        if a.rank() == 1 && b.rank() == 1 && !a.data.is_empty() && a.len() == b.len() {
                            return Ok(Value::Flt((self.dot_kernel)(&a.data, &b.data)));
                        }
                    }
                }
                // two numbers (the call-heavy programs): the arithmetic and the comparisons without the pairing routine
                #[cfg(feature = "speed")]
                if let Some(v) = ops::scalar_pair(def.atomic, &x, &y) {
                    // (both are numbers: nothing to release)
                    core::mem::forget(x);
                    core::mem::forget(y);
                    return Ok(v);
                }
                // an operand that is a temporary array is the result's buffer
                #[cfg(feature = "speed")]
                let (x, y) = match crate::fast::array_owned(def.atomic, x, y) {
                    Ok(v) => return Ok(v),
                    Err(p) => p,
                };
                #[cfg(feature = "host")]
                if let Some(r) = self.ext_dyad(def.glyph, &x, &y) {
                    return r.map_err(|e| self.at_operator(tree, id, e));
                }
                match def.atomic {
                    Some(a) => ops::atomic(&self.syms, a, &x, &y),
                    None => f(self, x, y),
                }
                .map_err(|e| self.at_operator(tree, id, e))
            },
        )
    }

    /// For `v::v,y` and `v::v:=y`, update unique storage when the primitive
    /// would return the same representation. Evaluate the right operand before
    /// looking up the slot: it may rebind or retain an alias to the target.
    #[cfg(feature = "speed")]
    #[inline(never)]
    fn collection_assign(&mut self, tree: &Rc<Tree>, id: NodeId, l: NodeId, r: NodeId) -> Option<Result<Value>> {
        let s = match tree.node(l) {
            Node::Sym(s) if Tree::is_real(l) => *s,
            _ => return None,
        };
        let (op, l2, r2) = match tree.node(r) {
            Node::Dyad { op, l: l2, r: r2, missing: false } if Tree::is_real(r) && Tree::is_real(*r2) => (*op, *l2, *r2),
            _ => return None,
        };
        if !matches!(tree.node(l2), Node::Sym(t) if *t == s) {
            return None;
        }
        let def = self.op_def(op).ok()?;
        if !matches!(def.glyph, "," | ":=") || sym::is_arg(s) || self.scopes.len() > 1 || self.journal.is_some() {
            return None;
        }
        #[cfg(feature = "host")]
        if self.post || self.host_numeric.is_some() {
            return None;
        }
        // (the evaluation of the dyad is a level of nesting; where a limit would be met, `eval` is what reports it)
        if self.depth + 2 >= self.cfg.max_depth || self.check_stack().is_err() {
            return None;
        }
        self.depth += 1;
        if self.depth > self.max_depth_seen {
            self.max_depth_seen = self.depth;
        }
        let r = self.collection_update(tree, id, l, r, l2, r2, s, def);
        self.depth -= 1;
        Some(r)
    }

    #[cfg(feature = "speed")]
    fn collection_update(&mut self, tree: &Rc<Tree>, id: NodeId, l: NodeId, r: NodeId, l2: NodeId, r2: NodeId, s: SymId, def: &'static ops::OpDef) -> Result<Value> {
        let at_dyad = |e: Error| -> Error {
            let mut e = e;
            if e.span.is_none() {
                if let Some(sp) = tree.span(r) {
                    e.span = Some(sp);
                    e.source = tree.source.clone();
                }
            }
            e
        };
        let y = self.eval_op(tree, r2, false)?;
        if let Some(slot) = self.collection_slot(s) {
            let updated = if def.glyph == ":=" {
                match ops::amend_packed(slot, &y) {
                    Ok(updated) => updated,
                    Err(e) => return Err(at_dyad(self.at_operator(tree, r, e))),
                }
            } else {
                Self::append_in_place(slot, &y)
            };
            if updated {
                return Ok(slot.dup());
            }
        }
        let x = self.eval_op(tree, l2, false)?;
        let f = def.dyad.ok_or_else(|| Error::internal("collection update has no dyad"))?;
        #[cfg(feature = "host")]
        let result = self.ext_dyad(def.glyph, &x, &y).unwrap_or_else(|| f(self, x, y));
        #[cfg(not(feature = "host"))]
        let result = f(self, x, y);
        let v = result.map_err(|e| self.at_operator(tree, r, e)).map_err(&at_dyad)?;
        if let Some(e) = crate::value::take_deferred() {
            return Err(e);
        }
        self.define(tree, l, v).map_err(|e| self.at_operator(tree, id, e))
    }

    /// Where `assign` of the name `s` would store a value that is already bound: the slot in a frame or the global; `None` where it would do
    /// anything else, or the slot is unassigned.
    #[cfg(feature = "speed")]
    fn collection_slot(&mut self, s: SymId) -> Option<&mut Value> {
        if self.syms.qual_base(s).is_some() {
            return None;
        }
        if let Some(index) = self.local_slot(s) {
            return self.slots[index].1.as_mut();
        }
        // Module globals have their own lookup rules (including classic module
        // names and system fallbacks). Leave them to lookup and assign.
        if self.cur_mod != 0 || self.scopes.len() > 1 {
            return None;
        }
        self.globals.get_mut(s.0 as usize)?.as_mut()
    }

    #[cfg(feature = "speed")]
    fn append_in_place(slot: &mut Value, y: &Value) -> bool {
        match (slot, y) {
            (Value::Str(a), Value::Str(b)) => Rc::get_mut(a).map_or(false, |t| t.append(b.as_str(), b.len())),
            (Value::Str(a), Value::Char(c)) => {
                let mut buf = [0u8; 4];
                Rc::get_mut(a).map_or(false, |t| t.append(c.encode_utf8(&mut buf), 1))
            }
            (Value::Ints(a), Value::Int(i)) if a.rank() == 1 => match Rc::get_mut(a) {
                Some(arr) => arr.data.try_reserve(1).is_ok() && {
                    arr.data.push(*i);
                    true
                },
                None => false,
            },
            (Value::Ints(a), Value::Ints(b)) if a.rank() == 1 && b.rank() == 1 && !Rc::ptr_eq(a, b) => match Rc::get_mut(a) {
                Some(arr) => arr.data.try_reserve(b.data.len()).is_ok() && {
                    arr.data.extend_from_slice(&b.data);
                    true
                },
                None => false,
            },
            // A list of records remains mixed after concatenation. Packed numeric
            // rows and host collection hooks still use the normalising constructor.
            (Value::List(a), Value::List(b)) if matches!(a.first(), Some(Value::List(_))) => {
                #[cfg(feature = "host")]
                if a.may_reach_host_values() || b.may_reach_host_values() {
                    return false;
                }
                let Some(list) = Rc::get_mut(a) else { return false };
                if list.reserve_append(b.iter().cloned()).is_err() {
                    return false;
                }
                list.append_reserved(b.iter().cloned());
                true
            }
            _ => false,
        }
    }

    /// An error of an operator itself, as it comes without a position: the position of the operator (KlongPy `op_span`), not of the whole
    /// expression (an error from an operand, or from a function the operator called, has its own).
    #[cfg(not(feature = "diag"))]
    #[inline(always)]
    fn at_operator(&self, _tree: &Rc<Tree>, _id: NodeId, e: Error) -> Error {
        e
    }

    #[cfg(feature = "diag")]
    #[cold]
    #[inline(never)]
    fn at_operator(&self, tree: &Rc<Tree>, id: NodeId, mut e: Error) -> Error {
        if e.span.is_some() || matches!(e.kind, Kind::Interrupt | Kind::Memory) {
            return e;
        }
        if let Some(sp) = self.operator_span(tree, id) {
            e.span = Some(sp);
            e.source = tree.source.clone();
        }
        e
    }

    /// Where the operator of a monad, dyad or adverb-chain node is written.
    #[cfg(feature = "diag")]
    fn operator_span(&self, tree: &Tree, id: NodeId) -> Option<crate::error::Span> {
        let text = tree.source.as_ref()?.text.as_ref();
        let (st, _) = tree.span(id)?;
        match tree.node(id) {
            Node::Monad { op, .. } => {
                let g = self.syms.name(*op);
                text.get(st as usize..)?.starts_with(g).then(|| (st, st + g.len() as u32))
            }
            Node::Dyad { op, l, .. } => {
                let g = self.syms.name(*op);
                let (_, mut p) = tree.span(*l)?;
                let b = text.as_bytes();
                while (p as usize) < b.len() && (b[p as usize].is_ascii_whitespace() || b[p as usize] == b')') {
                    p += 1;
                }
                text.get(p as usize..)?.starts_with(g).then(|| (p, p + g.len() as u32))
            }
            Node::Adv { verb, advs, .. } => {
                let (vs, ve) = tree.span(*verb)?;
                let mut e = ve;
                for a in tree.ids(*advs) {
                    e += self.syms.name(SymId(*a)).len() as u32;
                }
                Some((vs, e))
            }
            _ => None,
        }
    }

    /// `l:=v`. Like `define`, but binds strictly in the current function frame without mutating globals.
    #[inline(never)]
    fn define_local(&mut self, tree: &Rc<Tree>, l: NodeId, v: Value) -> Result<Value> {
        if !Tree::is_real(l) {
            return Ok(v);
        }
        match tree.node(l) {
            Node::Sym(s) | Node::QSym(s) => {
                self.assign_local(*s, v.clone())?;
                Ok(v)
            }
            Node::Destructure(names) => {
                let names = tree.ids(*names);
                let n = names.len();
                #[cfg(feature = "host")]
                let v = match &v {
                    Value::Ext(e) => match e.0.host_items() {
                        Some(r) => r?,
                        None => v,
                    },
                    _ => v,
                };
                if !v.is_iterable() {
                    return Err(Error::typ(crate::msg!("cannot destructure {} into {} name{}", v.describe(), n, if n != 1 { "s" } else { "" }))
                        .with_hint("the right side of [a b c]:=value must be a list or a string"));
                }
                let m = v.len().unwrap_or(0);
                if m != n {
                    return Err(Error::shape(crate::msg!(
                        "cannot destructure {} value{} into {} name{}",
                        m,
                        if m != 1 { "s" } else { "" },
                        n,
                        if n != 1 { "s" } else { "" }
                    ))
                    .with_hint("the list needs exactly one element for each name"));
                }
                for (i, &name) in names.iter().enumerate() {
                    self.assign_local(SymId(name), v.item(i))?;
                }
                Ok(v)
            }
            _ => Ok(v),
        }
    }

    /// `l::v`. The left side is not evaluated.
    #[inline(never)]
    fn define(&mut self, tree: &Rc<Tree>, l: NodeId, v: Value) -> Result<Value> {
        if !Tree::is_real(l) {
            return Ok(v);
        }
        match tree.node(l) {
            Node::Sym(s) | Node::QSym(s) => {
                self.assign(*s, v.clone())?;
                Ok(v)
            }
            Node::Destructure(names) => {
                let names = tree.ids(*names);
                let n = names.len();
                #[cfg(feature = "host")]
                let v = match &v {
                    Value::Ext(e) => match e.0.host_items() {
                        Some(r) => r?,
                        None => v,
                    },
                    _ => v,
                };
                if !v.is_iterable() {
                    return Err(Error::typ(crate::msg!("cannot destructure {} into {} name{}", v.describe(), n, if n != 1 { "s" } else { "" }))
                        .with_hint("the right side of [a b c]::value must be a list or a string"));
                }
                let m = v.len().unwrap_or(0);
                if m != n {
                    return Err(Error::shape(crate::msg!(
                        "cannot destructure {} value{} into {} name{}",
                        m,
                        if m != 1 { "s" } else { "" },
                        n,
                        if n != 1 { "s" } else { "" }
                    ))
                    .with_hint("the list needs exactly one element for each name"));
                }
                self.assign_many(names.iter().enumerate().map(|(i, &name)| (SymId(name), v.item(i))))?;
                Ok(v)
            }
            // "1::5": accepted at strict level 0, binds nothing (legacy)
            _ => Ok(v),
        }
    }

    /// A quoted symbol `:foo`. Strict levels 0 and 1 keep the legacy rule: the variable's
    /// value when one is defined, the symbol otherwise. Level 2: always the symbol.
    #[inline(never)]
    fn quoted(&mut self, s: SymId) -> Result<Value> {
        // :undefined is the undefined value at every level
        if self.syms.name(s) == "undefined" {
            return Ok(Value::Undefined);
        }
        if self.cfg.strict == 2 || self.syms.qual_base(s).is_some() {
            // (a quoted `a.b` is a symbol: only an expression `a.b` reads an entry)
            return Ok(Value::Sym(s));
        }
        Ok(match self.lookup(s) {
            Ok(Some(v)) => v,
            _ => Value::Sym(s),
        })
    }

    // ----- calls ---------------------------------------------------------------------------------

    /// (The lists are as long as a call has arguments, which the program decides.)
    fn layer_args(layer: Layer) -> Result<Vec<Option<Arg>>> {
        Ok(match layer {
            Layer::None => Vec::new(),
            Layer::Tree(tree, r) => {
                let ids = tree.ids(r);
                let mut out = try_vec(ids.len())?;
                out.extend(ids.iter().map(|&q| if q == NONE.0 { None } else { Some(Arg::Code(tree.clone(), NodeId(q))) }));
                out
            }
            Layer::Vals(v) => {
                let mut out = try_vec(v.len())?;
                out.extend(v.into_iter().map(|x| Some(Arg::Val(x))));
                out
            }
            Layer::Slots(v) => {
                let mut out = try_vec(v.len())?;
                out.extend(v.into_iter().map(|q| match q {
                    Slot::Hole => None,
                    Slot::Val(x) => Some(Arg::Val(x)),
                    Slot::Code(t, id) => Some(Arg::Code(t, id)),
                }));
                out
            }
        })
    }

    /// KlongPy `merge_projections`: the holes of the innermost projection are filled, in
    /// order, from the argument lists that came after it. `layers` is innermost first.
    fn merge(layers: Vec<Vec<Option<Arg>>>) -> Vec<Option<Arg>> {
        let mut it = layers.into_iter();
        let mut sparse = match it.next() {
            Some(s) => s,
            None => return Vec::new(),
        };
        if !sparse.iter().any(|q| q.is_none()) {
            return sparse;
        }
        // Each later layer is the argument list of a call of the projection the layers before
        // it make: its arguments go to the empty slots in order, starting at the first empty
        // slot, and an argument it leaves empty leaves that slot empty.
        for fa in it {
            let mut j = 0;
            for slot in sparse.iter_mut() {
                if j >= fa.len() {
                    break;
                }
                if slot.is_none() {
                    *slot = fa[j].clone();
                    j += 1;
                }
            }
        }
        sparse
    }

    /// Strict level 2 (and functions with named parameters at every level): a call of a
    /// projection must not supply more arguments than the projection has holes.
    fn check_projection(&self, callee: &Value, layers: &[Vec<Option<Arg>>]) -> Result<()> {
        let mut sparse: Vec<bool> = try_vec(layers.first().map(|l| l.len()).unwrap_or(0))?;
        if let Some(l) = layers.first() {
            sparse.extend(l.iter().map(|q| q.is_some()));
        }
        for fa in layers.iter().skip(1) {
            let mut holes = 0;
            let mut j = 0;
            for slot in sparse.iter_mut() {
                if !*slot {
                    holes += 1;
                    if j < fa.len() {
                        *slot = fa[j].is_some();
                        j += 1;
                    }
                }
            }
            if fa[j.min(fa.len())..].iter().any(|q| q.is_some()) {
                return Err(self.too_many(callee, holes, fa.iter().filter(|q| q.is_some()).count()));
            }
        }
        Ok(())
    }

    fn too_many(&self, callee: &Value, takes: usize, given: usize) -> Error {
        let name = match callee {
            Value::Sym(s) if !sym::is_arg(*s) && *s != sym::DOT_F => self.syms.name(*s).split('`').next().unwrap_or("").into(),
            Value::Fn(f) => match &**f {
                Func::Native { name, .. } => String::from(self.syms.name(*name)),
                _ => String::from("the function"),
            },
            _ => String::from("the function"),
        };
        let what = match takes {
            0 => String::from("no arguments"),
            1 => String::from("1 argument"),
            n => crate::msg!("{} arguments", n),
        };
        Error::arity(crate::msg!("{} takes {}, got {}", name, what, given))
    }

    /// The named parameters of a function body, if it has any.
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_params_of")]
    fn params_of(f: &Value) -> Option<(Rc<Tree>, Range)> {
        if let Value::Fn(func) = f {
            if let Func::Code { tree, node, .. } = &**func {
                if let Node::Body { params, has_params: true, .. } = tree.node(*node) {
                    return Some((tree.clone(), *params));
                }
            }
        }
        None
    }

    /// The arity of a function written as a literal (`{x+y}`): how many arguments it takes; 0 for anything else.
    fn literal_arity(f: &Value) -> u8 {
        if let Value::Fn(func) = f {
            if let Func::Code { tree, node, .. } = &**func {
                if let Node::Fn { has_args: false, arity, .. } = tree.node(*node) {
                    return *arity;
                }
            } else if let Func::Lazy(l) = &**func {
                return if l.has_params { 0 } else { l.arity };
            }
        }
        0
    }

    fn is_wild(f: &Value) -> bool {
        matches!(f, Value::Fn(func) if matches!(&**func, Func::Native { arity, .. } if *arity == WILDCARD))
    }

    fn check_wild_width(f: &Value, n: usize) -> Result<()> {
        if !cfg!(feature = "wide-args") && n > 3 && Self::is_wild(f) {
            return Err(Error::arity(crate::msg!("system calls support at most 3 arguments on this build, got {}", n)));
        }
        Ok(())
    }

    /// Argument `k` (written as node `q`) of a call of `f` is a function literal with no parameters, and `f` is a system function that
    /// takes a function there (`.try`, `.async`, `.timer`): the literal is that function, not its value. Everywhere else a literal
    /// without parameters is called where it is written, as in classic Klong (`f({41})` hands `f` the number 41); a system function
    /// that wants a function could never have used that, so this takes a meaning that was an error (docs/language-additions.md).
    #[inline]
    fn is_function_slot(&self, tree: &Tree, f: &Value, k: usize, q: u32) -> bool {
        if !matches!(tree.node(NodeId(q)), Node::Fn { has_args: false, .. }) {
            return false;
        }
        let Value::Fn(func) = f else { return false };
        let Func::Native { name, .. } = &**func else { return false };
        match self.syms.name(*name) {
            ".try" => k == 0,
            ".async" => k < 2,
            ".timer" => k == 2,
            _ => false,
        }
    }

    fn is_native(f: &Value) -> bool {
        matches!(f, Value::Fn(func) if matches!(&**func, Func::Native { .. }))
    }

    fn eval_arg(&mut self, a: &Arg) -> Result<Value> {
        match a {
            Arg::Code(tree, id) => {
                // (an argument written in another module, of a projection completed here, is read where it was written)
                let m = tree.module.get();
                if m == self.cur_mod {
                    return self.eval(tree, *id, true);
                }
                let saved = self.enter_mod(m);
                let r = self.eval(tree, *id, true);
                self.leave_mod(saved);
                r
            }
            Arg::Val(v) => Ok(v.clone()),
        }
    }

    /// Resolve the remaining callee after the initial passes have collected three
    /// projection layers. Commit a completed lookup and its additional layers together.
    #[inline(never)]
    fn resolve_deeper(&mut self, f: &mut Value, layers: &mut Vec<Layer>, arity: &mut u8, node: &mut bool) -> Result<()> {
        let mut g = f.clone();
        let mut g_arity = *arity;
        let mut g_node = *node;
        let before = layers.len();
        let mut settled = false;
        for _ in 0..256 {
            let n = layers.len();
            let was = g_arity;
            let prev = g.clone();
            self.resolve(&mut g, layers, &mut g_arity, &mut g_node, false)?;
            if layers.len() == n && was == g_arity && same_value(&prev, &g) {
                settled = true;
                break;
            }
        }
        // A settled code node can be an operator or call expression in the
        // body of a classic function.
        let reached_body = !same_value(f, &g)
            && match &g {
                Value::Sym(_) => false,
                Value::Fn(func) => match &**func {
                    Func::Code { .. } | Func::Native { .. } => true,
                    Func::Lazy(l) => !l.kgfn,
                    Func::Proj { .. } => false,
                },
                _ => true,
            };
        if settled && reached_body {
            *f = g;
            *arity = g_arity;
            *node = g_node;
        } else {
            layers.truncate(before);
        }
        Ok(())
    }

    /// A call that goes through projections: its layers merged. Apart from the common case, which is
    /// on the way of every level of recursion and so keeps its stack frame small.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_call_slow(&mut self, tree: &Rc<Tree>, id: NodeId, layers: &mut Vec<Layer>, callee: Value, mut f: Value, mut arity: u8, mut node: bool) -> Result<Value> {
        if layers.len() == 4 {
            self.resolve_deeper(&mut f, layers, &mut arity, &mut node)?;
        }
        let mut lists: Vec<Vec<Option<Arg>>> = try_vec(layers.len())?;
        for layer in layers.drain(..) {
            try_push(&mut lists, Self::layer_args(layer)?)?;
        }
        lists.reverse();
        let named = Self::params_of(&f);
        if self.cfg.strict == 2 || named.is_some() {
            self.check_projection(&callee, &lists)?;
        }
        let merged = Self::merge(lists);
        let n = merged.len();
        let holes = merged.iter().filter(|q| q.is_none()).count();
        if let Some((ptree, params)) = named {
            let m = params.len as usize;
            if n != m {
                if n > m || !node {
                    return Err(self.too_many(&callee, m, n - holes));
                }
                return self.projection(tree, id, Some(holes), m);
            }
            if holes > 0 {
                return self.projection(tree, id, Some(holes), m);
            }
            let mut c = 0;
            for (k, q) in merged.iter().enumerate() {
                if let Some(a) = q {
                    let v = self.eval_arg(a);
                    let v = self.args_or(c, v)?;
                    self.arg(c, SymId(ptree.ids(params)[k]), v)?;
                    c += 1;
                }
            }
            return self.run_fn(f, c);
        }
        if n < arity as usize || holes > 0 {
            return self.projection(tree, id, Some(holes), arity as usize);
        }
        if n > arity as usize && self.cfg.strict == 2 && !Self::is_native(&f) {
            return Err(self.too_many(&callee, arity as usize, n));
        }
        Self::check_wild_width(&f, n)?;
        let mut c = 0;
        for (k, q) in merged.iter().take(3).enumerate() {
            if let Some(a) = q {
                let v = self.eval_arg(a);
                let v = self.args_or(c, v)?;
                self.arg(c, SymId(k as u32), v)?;
                c += 1;
            }
        }
        #[cfg(feature = "wide-args")]
        if n > 3 && Self::is_wild(&f) {
            let extra_len = merged.iter().skip(3).flatten().count();
            let mut extra = self.args_or(c, try_vec(extra_len))?;
            for a in merged.iter().skip(3).flatten() {
                let v = self.eval_arg(a);
                let v = self.args_or(c, v)?;
                self.args_or(c, try_push(&mut extra, v))?;
            }
            self.extra_args = extra;
        }
        self.run_fn(f, c)
    }

    /// Preserve callees supplied by a local or module binding even when the
    /// caller completing the projection cannot see that binding.
    fn projected_callee(&mut self, a: Value) -> Value {
        if let Value::Sym(s) = a {
            // (a projection made in a module, or of a qualified name, holds the function: it is completed wherever it was passed to)
            if sym::is_arg(s) || s == sym::DOT_F || self.cur_mod != 0 || self.syms.qual_base(s).is_some() || self.local_slot(s).is_some() {
                if let Ok(Some(v)) = self.lookup(s) {
                    if sym::is_arg(s) || s == sym::DOT_F || Self::is_fn_value(&v) {
                        return v;
                    }
                }
            }
        }
        a
    }

    /// The value of the written call `id` when it does not supply every argument (KlongPy
    /// `_projection`): a projection with an empty slot for each argument still
    /// missing. An argument may be left empty, f(1;), or left off the end, f(1); the two are the
    /// same thing. `merged_holes` is the number of empty slots after the arguments were merged
    /// into the projection the call calls (None: it calls none); `need` the number of arguments
    /// the function takes.
    ///
    /// Inside a function the arguments are evaluated here, once, and the projection holds their
    /// values (they are the function's arguments and locals, gone when the projection is
    /// completed). At top level it keeps the argument expressions, evaluated each time it is
    /// completed (legacy: a::1;g::f(a;);a::2 completes with 2).
    #[inline(never)]
    fn projection(&mut self, tree: &Rc<Tree>, id: NodeId, merged_holes: Option<usize>, need: usize) -> Result<Value> {
        let (a, ids, inline_literal) = match tree.node(id) {
            Node::Fn { a, args, has_args: true, literal, .. } => (*a, tree.ids(*args), *literal),
            // not a call: a function value
            _ => return Ok(self.literal_value(tree, id)),
        };
        let own_holes = ids.iter().filter(|&&q| q == NONE.0).count();
        let pad = match merged_holes {
            Some(h) => h.saturating_sub(own_holes),
            None => need.saturating_sub(ids.len()),
        };
        let mut slots: Vec<Slot> = try_vec(ids.len() + pad)?;
        if !self.frames.is_empty() || self.cur_mod != 0 {
            for &q in ids {
                let pushed = if q == NONE.0 { Slot::Hole } else { Slot::Val(self.eval(tree, NodeId(q), true)?) };
                try_push(&mut slots, pushed)?;
            }
        } else {
            let callee_is_arg = matches!(tree.node(a), Node::Sym(s) if sym::is_arg(*s));
            if pad == 0 && !callee_is_arg {
                return Ok(Value::Fn(Rc::new(Func::code(tree.clone(), id))));
            }
            for &q in ids {
                try_push(&mut slots, if q == NONE.0 { Slot::Hole } else { Slot::Code(tree.clone(), NodeId(q)) })?;
            }
        }
        for _ in 0..pad {
            try_push(&mut slots, Slot::Hole)?;
        }
        let callee = match inline_literal.then(|| self.current_callback_scope()).flatten() {
            Some(callback) => Value::Fn(Rc::new(Func::Code { tree: tree.clone(), node: a, callback: Some(callback) })),
            None => self.projected_callee(self.node_value(tree, a)),
        };
        self.make_projection(callee, slots)
    }

    /// The projection `apply` returns when the values do not complete `f`: the values, held as
    /// they are, and one empty slot for each argument still missing.
    fn value_projection(&mut self, f: &Value, values: Vec<Value>, holes: usize) -> Result<Value> {
        let mut slots: Vec<Slot> = try_vec(values.len() + holes)?;
        slots.extend(values.into_iter().map(Slot::Val));
        for _ in 0..holes {
            try_push(&mut slots, Slot::Hole)?;
        }
        let callee = self.projected_callee(f.clone());
        self.make_projection(callee, slots)
    }

    fn make_projection(&mut self, callee: Value, slots: Vec<Slot>) -> Result<Value> {
        let f = Rc::new(Func::proj(callee, slots)?);
        if let Some(scope) = self.mslot(self.cur_mod).and_then(|i| self.modules.get_mut(i)) {
            let handles = &mut scope.projections;
            if handles.len() == handles.capacity() {
                handles.retain(|p| p.strong_count() != 0);
            }
            try_push(handles, Rc::downgrade(&f))?;
        }
        Ok(Value::Fn(f))
    }

    /// Apply a function to argument values that are already evaluated (KlongPy `apply`): no
    /// value is evaluated again. Every call made at run time (adverbs, the apply form of `@`,
    /// callbacks of the embedder) goes through here. With fewer values than the function takes,
    /// the unapplied call is the result.
    pub fn apply(&mut self, f: &Value, values: Vec<Value>, arity: Option<u8>) -> Result<Value> {
        self.apply_values(f, values, arity, false)
    }

    pub(crate) fn apply_at(&mut self, f: &Value, args: Value) -> Result<Value> {
        let args = match args.host_items() {
            Some(items) => items?,
            None => args,
        };
        let values = if args.is_list() { args.items()? } else { alloc::vec![args] };
        self.apply_values(f, values, Some(1), true)
    }

    fn apply_values(&mut self, f: &Value, values: Vec<Value>, arity: Option<u8>, project_named: bool) -> Result<Value> {
        #[cfg(feature = "std")]
        let _scope = self.evaluation_state.enter(self.cfg.max_nest, self.running != 0);
        #[cfg(feature = "std")]
        if self.running == 0 {
            // A call outside an evaluation is a program of its own: it sets the stack
            // base as `run` does
            return self.apply_top(f, values, arity, project_named);
        }
        self.apply_in(f, values, arity, project_named)
    }

    /// Apply a typed wire request, forwarding plain name results without
    /// narrowing scalar values to the host's arithmetic width.
    #[cfg(feature = "host")]
    pub fn apply_ipc(&mut self, f: &Value, values: Vec<Value>) -> Result<Value> {
        let saved = core::mem::replace(&mut self.ipc_float_reads, true);
        let result = self.apply(f, values, None);
        self.ipc_float_reads = saved;
        result
    }

    #[cfg(feature = "std")]
    #[cold]
    #[inline(never)]
    fn apply_top(&mut self, f: &Value, values: Vec<Value>, arity: Option<u8>, project_named: bool) -> Result<Value> {
        self.stack_base = stack_here();
        self.running += 1;
        let r = self.apply_in(f, values, arity, project_named);
        self.running -= 1;
        if self.running == 0 {
            self.release_caches();
        }
        r
    }

    /// The body of the function literal `f` when it is called with `given` arguments the short way: a literal of that arity, whose body needs
    /// nothing of `resolve` (a body that is a call with no empty argument resolves to itself, any other function literal or a quoted symbol
    /// under strict 2 is its business), and which has no named parameters.
    #[cfg(feature = "speed")]
    pub(crate) fn fast_body(&mut self, f: &Value, given: usize) -> Option<Value> {
        if let Value::Fn(func) = f {
            if let Func::Code { tree, node: id, callback } = &**func {
                if self.callback_base(*callback) != self.lex_base {
                    return None;
                }
                if let Node::Fn { a, has_args: false, arity, .. } = tree.node(*id) {
                    let plain = match tree.node(*a) {
                        Node::Fn { has_args, args, .. } => *has_args && !tree.ids(*args).contains(&NONE.0),
                        Node::QSym(_) => self.cfg.strict != 2,
                        _ => true,
                    };
                    #[cfg(feature = "host")]
                    let plain = plain && self.running != 0;
                    if *arity as usize == given && plain {
                        let g = self.node_value(tree, *a);
                        if Self::params_of(&g).is_none() {
                            return Some(g);
                        }
                    }
                }
            }
        }
        None
    }

    #[cfg(not(feature = "speed"))]
    #[inline(always)]
    pub(crate) fn fast_body(&mut self, _f: &Value, _given: usize) -> Option<Value> {
        None
    }

    /// Run the body `g` that `fast_body` found with the argument or arguments bound to `x` and `y`.
    #[cfg(feature = "speed")]
    #[inline]
    pub(crate) fn run_body(&mut self, g: Value, x: Value, y: Option<Value>) -> Result<Value> {
        self.arg(0, SymId(0), x)?;
        let mut n = 1;
        if let Some(y) = y {
            self.arg(1, SymId(1), y)?;
            n = 2;
        }
        self.run_fn(g, n)
    }

    /// `apply` of one or two values, for the adverbs: a function literal called with as many arguments as it takes (the common call of
    /// `{x*x}'a`, `{x+y}/a`) skips the argument list, the layers and the three resolutions and runs on a frame from the pool. Anything
    /// else is `apply` as it was.
    pub(crate) fn apply_fast(&mut self, f: &Value, x: Value, y: Option<Value>) -> Result<Value> {
        #[cfg(feature = "speed")]
        if let Some(g) = self.fast_body(f, 1 + y.is_some() as usize) {
            return self.run_body(g, x, y);
        }
        let mut v = try_vec(2)?;
        v.push(x);
        if let Some(y) = y {
            v.push(y);
        }
        self.apply(f, v, None)
    }

    /// Place already evaluated arguments in the named parameter slots. The caller checks the arity.
    #[inline]
    fn bind_named_values(&mut self, params: &[u32], values: Vec<Value>) -> Result<()> {
        for (k, v) in values.into_iter().enumerate() {
            self.arg(k, SymId(params[k]), v)?;
        }
        Ok(())
    }

    fn apply_in(&mut self, f: &Value, values: Vec<Value>, arity: Option<u8>, project_named: bool) -> Result<Value> {
        if let Value::Prim(op) = f {
            let mut it = values.into_iter();
            return match (it.next(), it.next()) {
                (Some(x), None) => self.monad(*op, x),
                (Some(x), Some(y)) => self.dyad(*op, x, y),
                _ => Err(Error::arity("an operator needs one or two operands")),
            };
        }
        let given = values.len();
        let mut g = f.clone();
        let mut f_arity = arity.unwrap_or(given.min(255) as u8);
        let mut node = false;
        let mut layers: Vec<Layer> = Vec::new();
        try_push(&mut layers, Layer::Vals(values))?;
        self.resolve(&mut g, &mut layers, &mut f_arity, &mut node, true)?;
        self.resolve(&mut g, &mut layers, &mut f_arity, &mut node, true)?;
        self.resolve(&mut g, &mut layers, &mut f_arity, &mut node, true)?;

        if layers.len() == 1 {
            let values = match layers.pop() {
                Some(Layer::Vals(v)) => v,
                _ => Vec::new(),
            };
            apply_named_ready!(self, f, g, values, given, project_named);
            if given < f_arity as usize {
                // a short call is a projection
                return self.value_projection(f, values, f_arity as usize - given);
            }
            if given > f_arity as usize && self.cfg.strict == 2 && !Self::is_native(&g) {
                return Err(self.too_many(f, f_arity as usize, given));
            }
            Self::check_wild_width(&g, given)?;
            #[cfg(feature = "wide-args")]
            let mut values = values;
            #[cfg(feature = "wide-args")]
            if given > 3 && Self::is_wild(&g) {
                let mut extra = try_vec(given - 3)?;
                extra.extend(values.drain(3..));
                self.extra_args = extra;
            }
            for (k, v) in values.into_iter().take(3).enumerate() {
                self.arg(k, SymId(k as u32), v)?;
            }
            return self.run_fn(g, given.min(3));
        }

        let keep: Vec<Value> = match &layers[0] {
            Layer::Vals(v) => {
                let mut out = try_vec(v.len())?;
                out.extend(v.iter().cloned());
                out
            }
            _ => Vec::new(),
        };
        if layers.len() == 4 {
            self.resolve_deeper(&mut g, &mut layers, &mut f_arity, &mut node)?;
        }
        let named = Self::params_of(&g);
        let mut lists: Vec<Vec<Option<Arg>>> = try_vec(layers.len())?;
        for layer in layers {
            try_push(&mut lists, Self::layer_args(layer)?)?;
        }
        lists.reverse();
        if named.is_some() || self.cfg.strict == 2 {
            self.check_projection(f, &lists)?;
        }
        let merged = Self::merge(lists);
        let n = merged.len();
        let holes = merged.iter().filter(|q| q.is_none()).count();
        if let Some((ptree, params)) = named {
            let m = params.len as usize;
            if n != m {
                return Err(self.too_many(f, m, n));
            }
            if holes > 0 {
                return if project_named {
                    self.value_projection(f, keep, holes)
                } else {
                    Err(self.too_many(f, given + holes, given))
                };
            }
            let mut c = 0;
            for (k, q) in merged.iter().enumerate() {
                if let Some(a) = q {
                    let v = self.eval_arg(a);
                    let v = self.args_or(c, v)?;
                    self.arg(c, SymId(ptree.ids(params)[k]), v)?;
                    c += 1;
                }
            }
            return self.run_fn(g, c);
        }
        if n < f_arity as usize || holes > 0 {
            // the values do not fill the projection: a projection over the slots that are left
            return self.value_projection(f, keep, holes);
        }
        Self::check_wild_width(&g, n)?;
        let mut c = 0;
        for (k, q) in merged.iter().take(3).enumerate() {
            if let Some(a) = q {
                let v = self.eval_arg(a);
                let v = self.args_or(c, v)?;
                self.arg(c, SymId(k as u32), v)?;
                c += 1;
            }
        }
        #[cfg(feature = "wide-args")]
        if n > 3 && Self::is_wild(&g) {
            let extra_len = merged.iter().skip(3).flatten().count();
            let mut extra = self.args_or(c, try_vec(extra_len))?;
            for a in merged.iter().skip(3).flatten() {
                let v = self.eval_arg(a);
                let v = self.args_or(c, v)?;
                self.args_or(c, try_push(&mut extra, v))?;
            }
            self.extra_args = extra;
        }
        self.run_fn(g, c)
    }

    /// The arms of `run_fn` that are not on the way of a recursion of Klong code, apart (see `eval_monad`).
    /// A symbol in call position that names no function: its value as a name.
    #[inline(never)]
    fn run_name(&mut self, f: Value, s: SymId, n: usize) -> Result<Value> {
        self.open_fn_frame(n, f, &[])?;
        let r = match self.lookup(s) {
            Ok(Some(v)) => Ok(v),
            Ok(None) => self.undefined(s),
            Err(e) => Err(e),
        };
        self.pop_frame();
        r
    }

    // ----- adverb chains --------------------------------------------------------------------------

    #[inline(never)]
    fn eval_adv(&mut self, tree: &Rc<Tree>, id: NodeId) -> Result<Value> {
        let (verb, verb_arity, advs, first_arity, dyad, l, r) = match tree.node(id) {
            Node::Adv { verb, verb_arity, advs, first_arity, dyad, l, r } => (*verb, *verb_arity, *advs, *first_arity, *dyad, *l, *r),
            _ => return Err(Error::internal("not an adverb chain")),
        };
        let advs = tree.ids(advs);
        let verb_val = self.node_value(tree, verb);
        #[cfg(feature = "speed")]
        let body = if matches!(tree.node(verb), Node::OpVal { .. }) { None } else { self.fast_body(&verb_val, verb_arity as usize) };
        let ch = Chain { tree, verb, verb_arity, verb_val, #[cfg(feature = "speed")] body, advs, first_arity };
        adverb_dispatch::eval_adverb_operands!(
            arity adverb_dispatch::last_arity(advs.len(), first_arity),
            monadic {
                #[cfg(feature = "speed")]
                if !dyad && ch.verb_arity == 2 && advs.len() == 1 && self.syms.name(SymId(advs[0])) == "/"
                    && matches!(tree.node(verb), Node::OpVal { op, .. } if self.syms.name(*op) == "+")
                    && Tree::is_real(r)
                {
                    if let Node::Dyad { op, l: left, r: right, missing: false } = *tree.node(r) {
                        if self.syms.name(op) == "*" {
                            // Evaluate both operands exactly once, in ordinary dyad order. When
                            // fusion applies the product sum is a scalar and Over is the identity.
                            let x = self.eval_with(tree, r, false, |ip| ip.eval_dyad::<true>(tree, r, op, left, right))?;
                            return self.chain_call(&ch, 1, x, None).map_err(|e| self.at_operator(tree, id, e));
                        }
                    }
                }
                let x = if dyad {
                    // legacy: the pair of operands is evaluated as a statement list
                    self.eval(tree, l, true)?;
                    self.eval(tree, r, true)?
                } else {
                    self.eval(tree, r, false)?
                };
                self.chain_call(&ch, advs.len(), x, None).map_err(|e| self.at_operator(tree, id, e))
            },
            left x = self.eval(tree, l, false),
            right y = self.eval(tree, r, false),
            dyadic self.chain_call(&ch, advs.len(), x, Some(y)).map_err(|e| self.at_operator(tree, id, e)),
        )
    }

    /// The error of an adverb chain (KlongPy `_chain_error`): an operator error that came without a position of its own (the verb
    /// applied by the adverb itself) names the whole chain and its operands: `cannot apply +/ (Plus-Over) to list of 2`.
    #[cfg(feature = "diag")]
    #[cold]
    #[inline(never)]
    pub(crate) fn chain_error(&self, ch: &Chain, operands: &[&Value], e: Error) -> Error {
        let mut e = e;
        let tree = ch.tree;
        if e.generic && e.span.is_none() {
            let (mut glyph, mut name) = match tree.node(ch.verb) {
                Node::OpVal { op, .. } => match ops::by_id(*op) {
                    Some(d) => (String::from(d.glyph), String::from(if ch.verb_arity == 1 { d.monad_name } else { d.dyad_name })),
                    None => (String::from(self.syms.name(*op)), String::new()),
                },
                _ => (String::from("f"), String::new()),
            };
            for (i, a) in ch.advs.iter().enumerate() {
                let g = self.syms.name(SymId(*a));
                glyph.push_str(g);
                let two = if i == 0 { ch.first_arity == 2 } else { false };
                let n = match (g, two) {
                    ("/", false) => "Over",
                    ("/", true) => "Over-Neutral",
                    ("\\", false) => "Scan-Over",
                    ("\\", true) => "Scan-Over-Neutral",
                    ("'", false) => "Each",
                    ("'", true) => "Each-2",
                    (":'", _) => "Each-Pair",
                    (":\\", _) => "Each-Left",
                    (":/", _) => "Each-Right",
                    (":*", _) => "Iterate",
                    ("\\~", false) => "Scan-Converging",
                    ("\\~", true) => "Scan-While",
                    _ => "",
                };
                if !n.is_empty() {
                    if !name.is_empty() {
                        name.push('-');
                    }
                    name.push_str(n);
                }
            }
            e = ops::whole_error(e, (&glyph, &name), operands, Some(&self.syms));
        }
        e
    }

    /// Leaf evaluation may skip bookkeeping only within both the observed peak and the current budget.
    #[cfg(feature = "speed")]
    #[inline(always)]
    fn checked_stack_window(&self) -> usize {
        self.max_stack_seen.min(self.cfg.stack_limit.unwrap_or(usize::MAX))
    }

    /// The native stack against `Config::stack_limit`: called wherever the evaluator recurses
    /// (a nested evaluation, a level of an adverb chain).
    #[cfg_attr(feature = "speed", inline(always))]
    #[cfg_attr(not(feature = "speed"), inline)]
    pub(crate) fn check_stack(&mut self) -> Result<()> {
        let used = self.stack_base.abs_diff(stack_here());
        self.max_stack_seen = self.max_stack_seen.max(used);
        if self.cfg.stack_limit.is_some_and(|limit| used > limit) {
            return Err(Error::range("expression nested too deeply").with_hint("the native stack budget of this build is used up"));
        }
        Ok(())
    }

}


/// What is known of a function value (`Interp::fn_info`).
#[cfg(feature = "diag")]
#[derive(Default)]
pub struct FnInfo {
    /// `function`, `projection`, `native` or `operator`.
    pub kind: &'static str,
    /// The number of arguments it takes (for a projection, the holes it still has).
    pub arity: u8,
    /// The named parameters of `f(a;b)::{...}`.
    pub params: Option<Vec<String>>,
    /// The locals declared by a leading `[a b]` in the body.
    pub locals: Vec<String>,
    /// The text of the function literal as written, and where.
    pub source: Option<String>,
    pub span: Option<crate::error::Span>,
    /// The same span in characters of the source text (`span` is in bytes).
    pub span_chars: Option<(usize, usize)>,
    pub projection: bool,
    /// A projection's arguments in order: a value, or `None` for a hole (an argument written as an expression is its source text).
    pub bound: Vec<Option<Value>>,
    /// What a projection or a call node calls.
    pub callee: Option<Value>,
    /// A system function's name.
    pub name: Option<String>,
}

fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Fn(x), Value::Fn(y)) => Rc::ptr_eq(x, y),
        (Value::Sym(x), Value::Sym(y)) => x == y,
        (Value::Fn(_), _) | (_, Value::Fn(_)) => false,
        _ => true,
    }
}

impl Kind {
    /// The exit line of the conformance runner protocol.
    pub fn protocol_line(self) -> String {
        crate::msg!("error: {}", self.name())
    }
}

#[cfg(test)]
mod stack_tests {
    use super::*;

    #[test]
    fn the_current_stack_budget_is_independent_of_an_earlier_peak() {
        let mut ip = Interp::new(Config::default(), Box::new(NoHooks));
        ip.cfg.stack_limit = Some(256);
        // Synthetic accounting values. No recursion or physical stack allocation is needed.
        ip.stack_base = stack_here().saturating_sub(16 * 1024);
        ip.max_stack_seen = usize::MAX;
        assert_eq!(ip.check_stack().unwrap_err().kind, Kind::Range);
        #[cfg(feature = "speed")]
        assert_eq!(ip.checked_stack_window(), 256);
    }
}

#[cfg(kani)]
mod native_call_proofs {
    use super::*;
    use core::mem::ManuallyDrop;

    // Model the startup interner as a consistent map of fixed names. The
    // global registry itself uses its real storage and lookup.
    fn registry_symbol(name: &str) -> Option<SymId> {
        match name {
            ".a" => Some(SymId(0)),
            ".b" => Some(SymId(2)),
            ".c" => Some(SymId(1)),
            _ => None,
        }
    }

    fn intern_registry_symbol(_: &mut Interner, name: &str) -> SymId {
        registry_symbol(name).expect("the harness registers only known symbols")
    }

    fn lookup_registry_symbol(_: &Interner, name: &str) -> Option<SymId> {
        registry_symbol(name)
    }

    #[kani::proof]
    #[kani::stub(Interner::new, Interner::empty)]
    #[kani::stub(Interner::intern, intern_registry_symbol)]
    #[kani::stub(Interner::lookup, lookup_registry_symbol)]
    fn registered_native_dyad_survives_global_lookup() {
        let (left, right, answer): (crate::Int, crate::Int, crate::Int) = kani::any();
        let f: ManuallyDrop<NativeFn> = ManuallyDrop::new(Rc::new(move |_, args| {
            assert!(matches!(args, [Value::Int(a), Value::Int(b)] if *a == left && *b == right));
            Ok(Value::Int(answer))
        }));
        let other: ManuallyDrop<NativeFn> = ManuallyDrop::new(Rc::new(|_, _| Ok(Value::Undefined)));
        let mut ip = ManuallyDrop::new(Interp::new(Config::default(), Box::new(NoHooks)));
        ip.register(".a", 2, Rc::clone(&f));
        ip.register(".b", 1, Rc::clone(&other));

        assert!(ip.global(".c").is_none());
        let loaded = ManuallyDrop::new(ip.global(".a"));
        let Some(Value::Fn(stored)) = &*loaded else { panic!("expected a registered function") };
        let Func::Native { name, arity, f: callable, .. } = &**stored else { panic!("expected a native dyad") };
        assert_eq!((*name, *arity), (SymId(0), 2));
        assert!(Rc::ptr_eq(callable, &f));
        let args = ManuallyDrop::new([Value::Int(left), Value::Int(right)]);
        let result = ManuallyDrop::new(callable(&mut ip, &args[..]));
        assert!(matches!(&*result, Ok(Value::Int(v)) if *v == answer));

        let loaded_other = ManuallyDrop::new(ip.global(".b"));
        let Some(Value::Fn(stored_other)) = &*loaded_other else { panic!("expected the second registered function") };
        let Func::Native { name, arity, f: callable, .. } = &**stored_other else { panic!("expected a native monad") };
        assert_eq!((*name, *arity), (SymId(2), 1));
        assert!(Rc::ptr_eq(callable, &other));
    }

    #[kani::proof]
    fn collect_two_machine_arguments_in_order() {
        let (outer, left, right): (crate::Int, crate::Int, crate::Int) = kani::any();
        let slots = [
            (SymId(0), Some(Value::Int(outer))),
            (SymId(0), Some(Value::Int(left))),
            (SymId(1), Some(Value::Int(right))),
        ];
        let actual = Interp::native_args(&slots, 2).expect("two positional arguments");
        assert!(matches!(actual.as_slice(), [Value::Int(a), Value::Int(b)] if *a == left && *b == right));
        core::mem::forget((slots, actual));
    }
}

#[cfg(all(kani, feature = "speed"))]
mod seeded_dispatch_proofs {
    use super::*;
    use core::mem::ManuallyDrop;

    #[kani::proof]
    #[kani::stub(Interner::new, Interner::empty)]
    fn named_fold_verb_has_no_literal_body_fast_path() {
        let step = SymId(kani::any());
        let mut tree = Tree::new(None);
        tree.nodes.push(Node::Sym(step));
        let tree = ManuallyDrop::new(Rc::new(tree));
        let mut ip = ManuallyDrop::new(Interp::new(Config::default(), Box::new(NoHooks)));
        let verb = ManuallyDrop::new(ip.node_value(&tree, NodeId(0)));
        assert!(matches!(&*verb, Value::Sym(actual) if *actual == step));
        assert!(ip.fast_body(&verb, 2).is_none());
    }

    fn observe_apply(ip: &mut Interp, f: &Value, values: Vec<Value>, arity: Option<u8>) -> Result<Value> {
        let values = ManuallyDrop::new(values);
        assert!(arity.is_none());
        let [(expected_step, Some(Value::Int(expected_total))), (_, Some(Value::Ints(expected_row)))] = ip.slots.as_slice()
        else { panic!("expected the proof's comparison values") };
        assert!(matches!(f, Value::Sym(step) if step == expected_step));
        let [Value::Int(total), Value::Ints(row)] = values.as_slice()
        else { panic!("expected the total followed by the row") };
        assert!(*total == *expected_total && Rc::ptr_eq(row, expected_row));
        assert_eq!(ip.depth, 0);
        ip.depth = 1;
        Ok(Value::Int(*total))
    }

    fn unexpected_literal_call(_: &mut Interp, _: Value, _: Value, _: Option<Value>) -> Result<Value> {
        panic!("a symbol cannot use the literal-body short path")
    }

    #[kani::proof]
    #[kani::stub(Interner::new, Interner::empty)]
    #[kani::stub(Interp::apply, observe_apply)]
    #[kani::stub(Interp::run_body, unexpected_literal_call)]
    fn named_verb_fast_fallback_preserves_two_ready_arguments() {
        let (total, price, quantity): (crate::Int, crate::Int, crate::Int) = kani::any();
        let step = SymId(kani::any());
        let mut ip = ManuallyDrop::new(Interp::new(Config::default(), Box::new(NoHooks)));
        let row = Value::ints(alloc::vec![price, quantity]);
        ip.slots = alloc::vec![(step, Some(Value::Int(total))), (step, Some(row.clone()))];
        let result = ManuallyDrop::new(ip.apply_fast(&Value::Sym(step), Value::Int(total), Some(row)));
        assert_eq!(ip.depth, 1);
        assert!(matches!(&*result, Ok(Value::Int(actual)) if *actual == total));
    }
}

#[cfg(test)]
mod named_frame_tests {
    use super::*;

    // Opening and closing a named call must release its copies of the row and
    // function, leave the caller's slot in place and restore its shadow count.
    #[test]
    fn named_step_frame_releases_ready_values() {
        let mut ip = Interp::new(Config::default(), Box::new(NoHooks));
        let outer = crate::Int::MIN;
        let total = crate::Int::MAX;
        let row = Rc::new(crate::value::Arr::vec(alloc::vec![13, -7]));
        let mut tree = Tree::new(None);
        let total_name = ip.syms.intern("total");
        let row_name = ip.syms.intern("row");
        tree.extra = alloc::vec![total_name.0, row_name.0];
        let empty = Range { start: 0, len: 0 };
        let params = Range { start: 0, len: 2 };
        tree.nodes.push(Node::Body { stmts: empty, locals: empty, params, has_params: true });
        let body = Rc::new(Func::code(Rc::new(tree), NodeId(0)));
        ip.slots = Vec::with_capacity(4);
        ip.frames = Vec::with_capacity(2);
        ip.slots.push((total_name, Some(Value::Int(outer))));
        assert!(ip.open_frame(1, 0).is_ok());
        ip.slots.push((total_name, Some(Value::Int(total))));
        ip.slots.push((row_name, Some(Value::Ints(Rc::clone(&row)))));
        assert!(ip.open_fn_frame(2, Value::Fn(Rc::clone(&body)), &[]).is_ok());
        assert_eq!(ip.frames.len(), 2);
        assert!(ip.frame_range(1) == (1..4));
        assert_eq!(ip.shadow[total_name.0 as usize], 2);
        assert!(matches!(&ip.slots[1], (id, Some(Value::Int(value))) if *id == total_name && *value == total));
        assert!(matches!(&ip.slots[2], (id, Some(Value::Ints(value))) if *id == row_name && Rc::ptr_eq(value, &row)));
        assert!(matches!(&ip.slots[3], (id, Some(Value::Fn(value))) if *id == sym::DOT_F && Rc::ptr_eq(value, &body)));
        ip.pop_frame();
        assert_eq!(ip.frames.len(), 1);
        assert!(ip.frame_range(0) == (0..1));
        assert!(matches!(ip.slots.as_slice(), [(id, Some(Value::Int(value)))] if *id == total_name && *value == outer));
        assert_eq!(ip.shadow[total_name.0 as usize], 1);
        assert_eq!(ip.shadow[row_name.0 as usize], 0);
        assert_eq!(ip.shadow[sym::DOT_F.0 as usize], 0);
        assert_eq!(Rc::strong_count(&row), 1);
        assert_eq!(Rc::strong_count(&body), 1);
        ip.pop_frame();
        assert!(ip.slots.is_empty() && ip.frames.is_empty());
    }
}

#[cfg(test)]
mod module_scope_sync_tests {
    use super::*;

    fn interp_with_module() -> Interp {
        let mut ip = Interp::new(Config::default(), Box::new(NoHooks));
        ip.register(
            ".module",
            1,
            Rc::new(|ip: &mut Interp, a: &[Value]| {
                match a.first() {
                    Some(Value::Int(0)) => ip.module_stop()?,
                    Some(Value::Sym(s)) => {
                        let base = crate::value::try_str(ip.syms.name(*s).split('`').next().unwrap_or(""))?;
                        ip.module_start(&base)?;
                    }
                    Some(Value::Str(s)) => ip.module_start(s.as_str())?,
                    _ => ip.module_stop()?,
                }
                Ok(ip.no_value())
            }),
        );
        ip.register(
            ".try",
            2,
            Rc::new(|ip: &mut Interp, a: &[Value]| {
                let r = match ip.apply(&a[0], Vec::new(), Some(0)) {
                    Ok(v) => alloc::vec![Value::Int(1), v],
                    Err(e) if e.kind == Kind::Interrupt => return Err(e),
                    Err(_) => alloc::vec![Value::Int(0), Value::Int(0)],
                };
                Value::from_items(r)
            }),
        );
        ip.register(
            ".E",
            1,
            Rc::new(|ip: &mut Interp, a: &[Value]| {
                let Some(Value::Str(s)) = a.first() else {
                    return Err(Error::typ(".E expects string"));
                };
                let text = crate::value::try_str(s.as_str())?;
                Ok(ip.run_global(&text, "<.E>")?.unwrap_or(Value::Undefined))
            }),
        );
        ip
    }

    fn err_kind<T>(r: Result<T>) -> Kind {
        match r {
            Err(e) => e.kind,
            Ok(_) => panic!("expected error, got Ok"),
        }
    }

    #[test]
    fn run_parsed_and_streamed_keep_module_synced_with_scopes_on_error() {
        let mut ip = interp_with_module();

        // 1. Post-parse eval error before `.module(:mymod)` keeps module `None` and scope `Plain`.
        assert_eq!(err_kind(ip.run("[1]@5; .module(:mymod)", "<t1>")), Kind::Range);
        assert_eq!(ip.current_module(), None);
        assert!(matches!(ip.scopes.last(), Some(Scope::Plain)));

        // 2. `check_statement` error before `.module(:mymod)` keeps module `None` and scope `Plain`.
        assert_eq!(err_kind(ip.run(".extern(\"f\";\"int -> int\"); .module(:mymod)", "<t2>")), Kind::Type);
        assert_eq!(ip.current_module(), None);
        assert!(matches!(ip.scopes.last(), Some(Scope::Plain)));

        // 3. Executed `.module(:a)` followed by error before `.module(0)` keeps `:a`.
        assert_eq!(err_kind(ip.run(".module(:a); secret::123; [1]@5; .module(0)", "<t3>")), Kind::Range);
        assert_eq!(ip.current_module(), Some("a"));
        assert!(matches!(ip.scopes.last(), Some(Scope::Module(id)) if ip.syms.name(*id) == "a"));

        // 4. Executed `.module(:a)` followed by error before `.module(:b)` keeps `:a`.
        assert_eq!(err_kind(ip.run(".module(:a); avar::1; [1]@5; .module(:b)", "<t4>")), Kind::Range);
        assert_eq!(ip.current_module(), Some("a"));
        assert!(matches!(ip.scopes.last(), Some(Scope::Module(id)) if ip.syms.name(*id) == "a"));

        // 5. `.E(...)` (`run_global`) failure restores `self.module` to `scopes.last()`.
        assert_eq!(err_kind(ip.run_global("[1]@5; .module(:mymod)", "<.E>")), Kind::Range);
        assert_eq!(ip.current_module(), Some("a"));
        assert!(matches!(ip.scopes.last(), Some(Scope::Module(id)) if ip.syms.name(*id) == "a"));

        // 6. Return to plain scope, then saturate `scopes` at JOURNALED - 1 = 32767.
        ip.run(".module(0)", "<stop>").ok().unwrap();
        assert_eq!(ip.current_module(), None);
        if ip.scopes.len() % 2 == 0 {
            ip.module_stop().unwrap();
        }
        while ip.scopes.len() < (JOURNALED - 1) as usize {
            ip.module_start("a").unwrap();
            ip.module_stop().unwrap();
        }
        assert_eq!(ip.scopes.len(), (JOURNALED - 1) as usize);
        assert!(matches!(ip.scopes.last(), Some(Scope::Plain)));

        // Both `run_parsed` and `run_streamed` keep `module == None` when `push_scope` fails.
        assert_eq!(err_kind(ip.run(".module(:overflow)", "<ovf-parsed>")), Kind::Range);
        assert_eq!(ip.current_module(), None);
        assert_eq!(err_kind(ip.run_streamed_owned(String::from(".module(:overflow)"), "<ovf-stream>")), Kind::Range);
        assert_eq!(ip.current_module(), None);

        // With `Module("keep")` at the top of 32767 scopes, failed `.module(:overflow)` keeps `"keep"`.
        ip.scopes.pop();
        ip.module_start("keep").unwrap();
        ip.module = Some(String::from("keep"));
        assert_eq!(ip.scopes.len(), (JOURNALED - 1) as usize);
        assert_eq!(err_kind(ip.run(".module(:overflow)", "<ovf-keep-parsed>")), Kind::Range);
        assert_eq!(ip.current_module(), Some("keep"));
        assert_eq!(err_kind(ip.run_streamed_owned(String::from(".module(:overflow)"), "<ovf-keep-stream>")), Kind::Range);
        assert_eq!(ip.current_module(), Some("keep"));

        // `.try({.module(:overflow)}; [])` returns Ok while keeping `"keep"` synced in both modes.
        assert!(ip.run(".try({.module(:overflow)}; [])", "<try-ovf-keep-parsed>").is_ok());
        assert_eq!(ip.current_module(), Some("keep"));
        assert!(matches!(ip.scopes.last(), Some(Scope::Module(id)) if ip.syms.name(*id) == "keep"));
        assert!(ip.run_streamed_owned(String::from(".try({.module(:overflow)}; [])\n:avg"), "<try-ovf-keep-stream>").is_ok());
        assert_eq!(ip.current_module(), Some("keep"));
    }

    #[test]
    fn run_parsed_and_streamed_sync_module_on_ok_branches_and_try() {
        let mut ip = interp_with_module();

        // 1. `.try` catches error before `.module(:mymod)` -> `None` / `Plain`.
        assert!(ip.run(".try({[1]@5; .module(:mymod)}; [])", "<try-parsed>").is_ok());
        assert_eq!(ip.current_module(), None);
        assert!(matches!(ip.scopes.last(), Some(Scope::Plain)));
        ip.run_streamed_owned(String::from(".try({[1]@5; .module(:mymod)}; [])\nplaina::1"), "<try-stream>").unwrap();
        assert_eq!(ip.current_module(), None);
        assert!(ip.global("plaina").is_some());

        // 2. False conditional branch & uncalled lambda keep `None` / `Plain`.
        assert_eq!(ip.run(":[0; .module(:mymod); 1]", "<cond-parsed>").unwrap().unwrap().as_int(), Some(1));
        assert_eq!(ip.current_module(), None);
        assert_eq!(ip.run("f::{.module(:mymod)}; 1", "<fn-parsed>").unwrap().unwrap().as_int(), Some(1));
        assert_eq!(ip.current_module(), None);
        ip.run_streamed_owned(String::from(":[0; .module(:mymod); 1]\nplainb::2\ng::{.module(:mymod)}; 1\nplainc::3"), "<branch-stream>").unwrap();
        assert_eq!(ip.current_module(), None);
        assert!(ip.global("plainb").is_some());
        assert!(ip.global("plainc").is_some());

        // Calling `f()` enters `:mymod`, and streamed `h::{.module(:mymod)}; h()` also works cleanly.
        ip.run("f()", "<call-f>").unwrap();
        assert_eq!(ip.current_module(), Some("mymod"));
        assert!(matches!(ip.scopes.last(), Some(Scope::Module(id)) if ip.syms.name(*id) == "mymod"));
        ip.run(".module(0)", "<exit-mymod>").unwrap();
        assert_eq!(ip.current_module(), None);
        ip.run_streamed_owned(String::from("h::{.module(:mymod)}; h()"), "<def-and-call-stream>").unwrap();
        assert_eq!(ip.current_module(), Some("mymod"));
        ip.run(".module(0)", "<exit-mymod2>").unwrap();

        // 3. Inside `:outer`, `.try({[1]@5; .module(0)}; [])` and false `:[0; .module(0); 1]` preserve `:outer`.
        ip.run(".module(:outer)", "<enter-outer>").unwrap();
        assert!(ip.run(".try({[1]@5; .module(0)}; [])", "<try-stop-parsed>").is_ok());
        assert_eq!(ip.current_module(), Some("outer"));
        assert!(matches!(ip.scopes.last(), Some(Scope::Module(id)) if ip.syms.name(*id) == "outer"));
        assert_eq!(ip.run(":[0; .module(0); 1]", "<cond-stop-parsed>").unwrap().unwrap().as_int(), Some(1));
        assert_eq!(ip.current_module(), Some("outer"));
        ip.run_streamed_owned(String::from(".try({[1]@5; .module(0)}; [])\n:[0; .module(0); 1]\ninouter::7"), "<try-stop-stream>").unwrap();
        assert_eq!(ip.current_module(), Some("outer"));
        assert!(ip.global("inouter`outer").is_some());

        // 4. `.try({.module(:overflow)}; [])` at 32,767 `Plain` scopes keeps `None`.
        ip.run(".module(0)", "<exit-outer>").unwrap();
        if ip.scopes.len() % 2 == 0 {
            ip.module_stop().unwrap();
        }
        while ip.scopes.len() < (JOURNALED - 1) as usize {
            ip.module_start("a").unwrap();
            ip.module_stop().unwrap();
        }
        assert!(ip.run(".try({.module(:overflow)}; [])", "<try-ovf-plain-parsed>").is_ok());
        assert_eq!(ip.current_module(), None);
        assert!(ip.run_streamed_owned(String::from(".try({.module(:overflow)}; [])"), "<try-ovf-plain-stream>").is_ok());
        assert_eq!(ip.current_module(), None);
    }

    #[cfg(feature = "host")]
    #[test]
    fn run_parsed_on_parsed_failure_syncs_module_from_scope() {
        let mut ip = interp_with_module();
        ip.on_parsed = Some(Rc::new(|_| Err(Error::typ("hook failed"))));
        assert_eq!(err_kind(ip.run("[1]; .module(:mymod)", "<hook>")), Kind::Type);
        assert_eq!(ip.current_module(), None);
        assert!(matches!(ip.scopes.last(), Some(Scope::Plain)));
    }

    #[test]
    fn file_module_and_run_global_keep_mod_classic_and_module_synced() {
        let mut ip = interp_with_module();

        // Single-batch `run_parsed` at `cur_mod == 0`: `.E` sees global scope (`Plain`), not unexecuted `:bogus`.
        let res = ip.run(":[0; .module(:bogus); 1]; .E(\":avg\")", "<batch-e>").unwrap().unwrap();
        assert_eq!(ip.format(&res), ":avg");
        assert_eq!(ip.current_module(), None);

        // File module (`cur_mod != 0`) inside `Plain`: unexecuted/caught `.module(:bogus*)` and `.E(...)` must not leak.
        let m1 = ip.module_new("realfmod.kg", "", false).unwrap();
        let body = concat!(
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
        );
        ip.module_run(m1, String::from(body), "realfmod.kg").unwrap();
        assert_eq!(ip.current_module(), None);
        assert_eq!(ip.mod_classic, None);
        let Value::Dict(exp1) = ip.module_get(m1, "export").unwrap() else { panic!("expected export dict") };
        let exp1 = exp1.borrow();
        for (name, expected) in [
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
            let v = exp1.get(&Value::text(name).unwrap()).unwrap();
            assert_eq!(ip.format(v), expected, "{name} in Plain file module");
        }
        drop(exp1);
        assert_eq!(ip.global("eleak").and_then(|v| v.as_int()), Some(99));
        assert!(ip.global("eleak`bogus3").is_none());

        // Inside `.module(:outer)`, a file module still isolates `:bogus*` and `.E(...)` sees `:outer`.
        ip.run(".module(:outer)", "<enter-outer>").unwrap();
        let m2 = ip.module_new("realfmod_outer.kg", "", false).unwrap();
        let outer_body = concat!(
            ":[0; .module(:bogus1); 1]\n",
            "s1:::avg\n",
            ".try({[1]@5; .module(:bogus2)}; [])\n",
            "s2:::avg\n",
            "f::{.module(:bogus3)}; 1\n",
            "s3:::avg\n",
            "e1::.E(\":avg\")\n",
            ".E(\"eleak2::77\")\n",
            ".module(:good)\n",
            "s4:::avg\n",
            "e2::.E(\":avg\")\n",
            "f::{.module(:bogus4)}; .E(\":avg\")\n",
            "s5:::avg\n",
            ".module(0)\n",
            "export:::{;\"s1\";s1;\"s2\";s2;\"s3\";s3;\"s4\";s4;\"s5\";s5;\"e1\";e1;\"e2\";e2}\n",
        );
        ip.module_run_static(m2, outer_body, "realfmod_outer.kg").unwrap();
        assert_eq!(ip.current_module(), Some("outer"));
        assert_eq!(ip.mod_classic, None);
        let Value::Dict(exp2) = ip.module_get(m2, "export").unwrap() else { panic!("expected export dict") };
        let exp2 = exp2.borrow();
        for (name, expected) in [
            ("s1", ":avg"),
            ("s2", ":avg"),
            ("s3", ":avg"),
            ("e1", ":avg`outer"),
            ("s4", ":avg`good"),
            ("e2", ":avg`outer"),
            ("s5", ":avg`good"),
        ] {
            let v = exp2.get(&Value::text(name).unwrap()).unwrap();
            assert_eq!(ip.format(v), expected, "{name} in :outer file module");
        }
        drop(exp2);
        assert_eq!(ip.global("eleak2`outer").and_then(|v| v.as_int()), Some(77));
        assert!(ip.global("eleak2`bogus3").is_none());

        // Failed `load` inside a file module restores `mod_classic` cleanly; nested `module_run` restores all three.
        let m3 = ip.module_new("nested_outer.kg", "", false).unwrap();
        let m4 = ip.module_new("nested_inner.kg", "", false).unwrap();
        ip.register(
            ".run_m4",
            0,
            Rc::new(move |ip: &mut Interp, _: &[Value]| {
                ip.module_run_static(m4, ".module(:inner)\n[1]@5", "nested_inner.kg")?;
                Ok(ip.no_value())
            }),
        );
        ip.register(
            ".load_bad",
            0,
            Rc::new(|ip: &mut Interp, _: &[Value]| {
                ip.load(".module(:badload)\n[1]@5", "<badload>")?;
                Ok(ip.no_value())
            }),
        );
        let nested_body = concat!(
            ".module(:outermod)\n",
            ".try({.run_m4()}; [])\n",
            "a1:::avg\n",
            ".try({.load_bad()}; [])\n",
            "a2:::avg\n",
            ".module(0)\n",
            "export:::{;\"a1\";a1;\"a2\";a2}\n",
        );
        ip.module_run_static(m3, nested_body, "nested_outer.kg").unwrap();
        assert_eq!(ip.current_module(), Some("outer"));
        assert_eq!(ip.mod_classic, None);
        let Value::Dict(exp3) = ip.module_get(m3, "export").unwrap() else { panic!("expected export dict") };
        let exp3 = exp3.borrow();
        assert_eq!(ip.format(exp3.get(&Value::text("a1").unwrap()).unwrap()), ":avg`outermod");
        assert_eq!(ip.format(exp3.get(&Value::text("a2").unwrap()).unwrap()), ":avg`outermod");
    }

    #[test]
    fn indirect_fn_module_calls_sync_inside_file_module() {
        let mut ip = interp_with_module();

        // Streamed (`run_streamed`) inside `cur_mod != 0`.
        let m_stream = ip.module_new("fcall_stream.kg", "", false).unwrap();
        let stream_body = concat!(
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
        );
        ip.module_run_static(m_stream, stream_body, "fcall_stream.kg").unwrap();
        assert_eq!(ip.current_module(), None);
        assert_eq!(ip.mod_classic, None);
        let Value::Dict(exp) = ip.module_get(m_stream, "export").unwrap() else { panic!("expected export dict") };
        let exp = exp.borrow();
        for (name, expected) in [("s1", ":avg`a"), ("s2", ":avg"), ("s3", ":avg`good"), ("s4", ":avg")] {
            let v = exp.get(&Value::text(name).unwrap()).unwrap();
            assert_eq!(ip.format(v), expected, "{name} in streamed file module");
        }
        drop(exp);

        // Parsed (`run_parsed`) inside `cur_mod != 0`.
        let m_parsed = ip.module_new("fcall_parsed.kg", "", false).unwrap();
        let saved = ip.enter_mod(m_parsed);
        assert_eq!(ip.run("f::{.module(:a)}; 1", "<p1>").unwrap().unwrap().as_int(), Some(1));
        assert_eq!(ip.current_module(), None);
        assert_eq!(ip.mod_classic, None);
        ip.run("f()", "<p2>").unwrap();
        assert_eq!(ip.mod_classic.as_deref(), Some("a"));
        assert_eq!(ip.current_module(), Some("a"));
        let avg_a = ip.run(":avg", "<p3>").unwrap().unwrap();
        assert_eq!(ip.format(&avg_a), ":avg`a");
        assert_eq!(ip.run("g::{.module(0)}; 1", "<p4>").unwrap().unwrap().as_int(), Some(1));
        assert_eq!(ip.current_module(), Some("a"));
        ip.run("g()", "<p5>").unwrap();
        assert_eq!(ip.mod_classic, None);
        assert_eq!(ip.current_module(), None);
        let avg_plain = ip.run(":avg", "<p6>").unwrap().unwrap();
        assert_eq!(ip.format(&avg_plain), ":avg");
        ip.run(".module(:good)", "<p7>").unwrap();
        assert_eq!(ip.current_module(), Some("good"));
        ip.run("g()", "<p8>").unwrap();
        assert_eq!(ip.mod_classic, None);
        assert_eq!(ip.current_module(), None);
        let avg_plain2 = ip.run(":avg", "<p9>").unwrap().unwrap();
        assert_eq!(ip.format(&avg_plain2), ":avg");
        ip.leave_mod(saved);
        assert_eq!(ip.current_module(), None);
        assert_eq!(ip.mod_classic, None);
    }

    #[test]
    fn cross_module_calls_isolate_module_and_mod_classic() {
        let mut ip = interp_with_module();
        let m_ef = ip.module_new("expfmod.kg", "", false).unwrap();
        let ef_body = concat!(
            "fnMod::{.module(:bogusrt); :avg}\n",
            "fnModErr::{.module(:boguserr); [1]@5}\n",
            "fnModE::{.module(:boguse); .E(\"1\"); :avg}\n",
            "fnGlobal::{.E(\".module(:global)\")}\n",
            "export:::{;\"fnMod\";fnMod;\"fnModErr\";fnModErr;\"fnModE\";fnModE;\"fnGlobal\";fnGlobal}\n",
        );
        ip.module_run_static(m_ef, ef_body, "expfmod.kg").unwrap();
        let ef_exp = ip.module_get(m_ef, "export").unwrap();
        let ef_sym = ip.syms.intern("ef");
        ip.set_global(ef_sym, ef_exp);

        // 1. From `cur_mod == 0` (`Plain`): `ef.fnModE()`, `ef.fnMod()`, and `.try({ef.fnModErr()}; [])`
        //    must not leak `self.module` or `mod_classic`.
        ip.run("ef.fnModE()", "<ef-mode-plain>").unwrap();
        assert_eq!(ip.current_module(), None);
        assert_eq!(ip.mod_classic, None);
        let avg_plain = ip.run(":avg", "<avg-plain>").unwrap().unwrap();
        assert_eq!(ip.format(&avg_plain), ":avg");
        ip.run("eleak::777", "<eleak-plain>").unwrap();
        assert_eq!(ip.global("eleak").and_then(|v| v.as_int()), Some(777));
        assert!(ip.global("eleak`boguse").is_none());

        ip.run("ef.fnMod()", "<ef-mod-plain>").unwrap();
        ip.run(".try({ef.fnModErr()}; [])", "<ef-moderr-plain>").unwrap();
        assert_eq!(ip.current_module(), None);
        assert_eq!(ip.mod_classic, None);

        // 2. From `cur_mod != 0` (`callerfmod.kg` inside `.module(:good2)`): `mod_classic` and `self.module`
        //    stay `Some("good2")` across `ef.fnMod()`, `.try({ef.fnModErr()}; [])`, and `ef.fnModE()`.
        let m_caller = ip.module_new("callerfmod.kg", "", false).unwrap();
        let caller_body = concat!(
            "ef::.E(\"ef\")\n",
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
        );
        ip.module_run_static(m_caller, caller_body, "callerfmod.kg").unwrap();
        assert_eq!(ip.current_module(), None);
        assert_eq!(ip.mod_classic, None);
        let Value::Dict(cexp) = ip.module_get(m_caller, "export").unwrap() else { panic!("expected caller export") };
        let cexp = cexp.borrow();
        for (name, expected) in [("a1", ":avg`good2"), ("a2", ":avg`good2"), ("a3", ":avg`good2"), ("a4", ":avg`good2")] {
            let v = cexp.get(&Value::text(name).unwrap()).unwrap();
            assert_eq!(ip.format(v), expected, "{name} in callerfmod.kg");
        }
        drop(cexp);

        // 3. From `cur_mod == 0` (`.module(:outer)`): `ef.fnModE()` preserves `:outer`.
        ip.run(".module(:outer)", "<enter-outer-ef>").unwrap();
        ip.run("ef.fnModE()", "<ef-mode-outer>").unwrap();
        assert_eq!(ip.current_module(), Some("outer"));
        assert_eq!(ip.mod_classic, None);
        let avg_outer = ip.run(":avg", "<avg-outer-ef>").unwrap().unwrap();
        assert_eq!(ip.format(&avg_outer), ":avg`outer");
        ip.run(".module(0)", "<exit-outer-ef>").unwrap();

        // 4. `ef.fnGlobal()` calling `.E(".module(:global)")` from `cur_mod == 0` mutates `self.scopes`,
        //    so `run_parsed` / `run_streamed` still syncs `self.module` to `Some("global")`.
        ip.run("ef.fnGlobal()", "<ef-global>").unwrap();
        assert_eq!(ip.current_module(), Some("global"));
        assert_eq!(ip.mod_classic, None);
        let avg_global = ip.run(":avg", "<avg-global>").unwrap().unwrap();
        assert_eq!(ip.format(&avg_global), ":avg`global");
        ip.run(".module(0)", "<exit-global>").unwrap();
        assert_eq!(ip.current_module(), None);
    }
}

#[cfg(kani)]
mod named_frame_proofs {
    use super::*;
    use core::mem::ManuallyDrop;

    const TOTAL: SymId = SymId(5);
    const ROW: SymId = SymId(6);

    #[kani::proof]
    fn named_body_exposes_two_parameter_ids_in_order() {
        let (total, row): (u32, u32) = kani::any();
        let mut tree = Tree::new(None);
        let empty = Range { start: 0, len: 0 };
        let params = Range { start: 1, len: 2 };
        tree.extra = alloc::vec![0, total, row];
        tree.nodes.push(Node::Body { stmts: empty, locals: empty, params, has_params: true });
        let tree = ManuallyDrop::new(Rc::new(tree));
        let body = ManuallyDrop::new(Value::Fn(Rc::new(Func::code(Rc::clone(&tree), NodeId(0)))));
        let actual = ManuallyDrop::new(Interp::params_of(&body));
        let Some((body_tree, range)) = &*actual else { panic!("expected named parameters") };
        assert!(Rc::ptr_eq(body_tree, &tree));
        assert!(matches!(body_tree.ids(*range), [a, b] if *a == total && *b == row));
    }

    #[kani::proof]
    #[kani::stub(Interner::new, Interner::empty)]
    fn bind_two_named_step_arguments() {
        let (outer, total, quantity, price): (crate::Int, crate::Int, crate::Int, crate::Int) = kani::any();
        let mut ip = ManuallyDrop::new(Interp::new(Config::default(), Box::new(NoHooks)));
        ip.slots = Vec::with_capacity(3);
        ip.slots.push((TOTAL, Some(Value::Int(outer))));
        let row = Value::ints(alloc::vec![quantity, price]);
        assert!(ip.bind_named_values(&[TOTAL.0, ROW.0], alloc::vec![Value::Int(total), row]).is_ok());

        let [(before_name, Some(Value::Int(before))), (total_name, Some(Value::Int(bound_total))), (row_name, Some(Value::Ints(bound_row)))] = ip.slots.as_slice()
        else { panic!("expected an outer slot followed by the named arguments") };
        assert!(*before_name == TOTAL && *before == outer);
        assert!(*total_name == TOTAL && *bound_total == total);
        assert!(*row_name == ROW && bound_row.rank() == 1);
        let [bound_quantity, bound_price] = bound_row.data.as_slice() else { panic!("expected two row elements") };
        assert!(*bound_quantity == quantity && *bound_price == price);
    }

    #[kani::proof]
    fn release_of_two_argument_frame_restores_shadow_counts() {
        let (caller, total, row): (u32, u32, u32) = kani::any();
        let stamp: u64 = kani::any();
        let before: [u32; 4] = kani::any();
        kani::assume(caller < 4 && total < 4 && row < 4);
        for count in before {
            kani::assume(count <= u32::MAX - 3);
        }
        // Payloads stay outside bookkeeping, including their destructors.
        let slots = [(SymId(caller), ()), (SymId(total), ()), (SymId(row), ()), (sym::DOT_F, ())];
        let mut shadow = before;
        let mut frame = FrameRef::enter(&slots[..3], &mut shadow, 2, stamp);
        let range = frame.range();
        assert!(range.start == 1 && range.end == 3 && frame.stamp == stamp);
        for i in 0..shadow.len() {
            let occurrences = u32::from(total as usize == i) + u32::from(row as usize == i);
            assert!(shadow[i] == before[i] + occurrences);
        }

        FrameRef::include_slot(Some(&mut frame), &mut shadow, sym::DOT_F);
        let range = frame.range();
        assert!(range.start == 1 && range.end == 4 && frame.stamp == stamp);
        for i in 0..shadow.len() {
            let occurrences = u32::from(total as usize == i)
                + u32::from(row as usize == i)
                + u32::from(sym::DOT_F.0 as usize == i);
            assert!(shadow[i] == before[i] + occurrences);
        }

        let truncate_at = frame.release(&slots, &mut shadow);
        assert!(truncate_at == 1);
        for i in 0..shadow.len() {
            assert!(shadow[i] == before[i]);
        }
    }
}

fn sys_dget(_ip: &mut Interp, args: &[Value]) -> Result<Value> {
    let d = &args[0];
    let k = &args[1];
    let def = &args[2];
    match d {
        Value::Dict(map) => match map.borrow().get(k) {
            Some(v) if !matches!(v, Value::Undefined) => Ok(v.clone()),
            _ => Ok(def.clone()),
        },
        Value::Undefined => Ok(def.clone()),
        _ => Err(Error::typ(".dget: first argument must be a dictionary")),
    }
}

#[cfg(kani)]
#[path = "interp/named_resolution_proofs.rs"]
mod named_resolution_proofs;
