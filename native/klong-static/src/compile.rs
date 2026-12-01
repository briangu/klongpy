//! The driver of the static compiler (`klongpy/static/compile.py`): check, evaluate the compile-time definitions under the native
//! interpreter (strict level 2), check again with the values, lower.
use crate::ast::{Conv, Lit};
use crate::check::{check_source, Diag, LitVal, Options, Report};
use crate::cli::render;
use crate::fixed as fx;
use crate::infer::{lower, Fail, StageValue};
use crate::ir::{dump, Program, V};
use crate::sig::{c_identifier, parse_type, Ty, C_KEYWORDS};
use klong_core::tree::Tree;
use klong_core::value::{Arr, WILDCARD};
use klong_core::{Config, Error, Value};
use klong_host::{Console, HostPlatform};
use klong_rt::Runtime;
use std::collections::HashMap;
use std::io::Write;
use std::rc::Rc;

pub struct Compiled {
    pub report: Report,
    pub values: HashMap<String, StageValue>,
    pub program: Program,
}

pub enum Failure {
    /// The program is outside the profile (before or after stage one): every diagnostic of the report.
    Check(Report),
    /// Lowering stopped at the first problem.
    Lower(Fail, Report),
    /// The interpreter failed while evaluating stage one.
    Run(Error),
    Read(String),
}

impl Failure {
    /// The error texts, one per diagnostic, as `KlongError.render` lays them out.
    pub fn render(&self) -> Vec<String> {
        match self {
            Failure::Check(r) => r.diagnostics.iter().map(|d| render(d, r)).collect(),
            Failure::Lower(f, r) => {
                let d = Diag { rule: f.rule, span: f.span, src: f.src, message: f.message.clone(), hint: f.hint.clone(), function: None };
                vec![render(&d, r)]
            }
            Failure::Run(e) => vec![e.render()],
            Failure::Read(m) => vec![m.clone()],
        }
    }
}

/// The default C prefix of a program: its file name without the extension, as a C identifier.
pub fn c_prefix(path: &str) -> String {
    let base = klong_core::module::last_part(path);
    let stem = match base.rfind('.') {
        Some(p) if p > 0 => &base[..p],
        _ => base,
    };
    let mut stem: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    if stem.is_empty() {
        stem = "prog".to_string();
    }
    if !stem.chars().next().unwrap().is_alphabetic() {
        stem = format!("prog_{}", stem);
    }
    if stem == "kg" || stem.starts_with("kg_") || C_KEYWORDS.contains(&stem.as_str()) {
        stem = format!("prog_{}", stem);
    }
    stem
}

/// A fixed-point value at compile time (the interpreter has no such kind): the raw scaled integers, their shape and type.
pub struct FixedBox {
    pub elem: String,
    pub shape: Vec<usize>,
    pub raw: Vec<i64>,
}

fn fixed_box(v: &Value) -> Option<&FixedBox> {
    if let Value::Ext(e) = v {
        e.0.as_any().downcast_ref::<FixedBox>()
    } else {
        None
    }
}

fn shape_of(v: &Value) -> Option<(Vec<usize>, Vec<f64>, bool)> {
    match v {
        Value::Int(i) => Some((Vec::new(), vec![*i as f64], true)),
        Value::Flt(f) => Some((Vec::new(), vec![*f as f64], false)),
        Value::Ints(a) => Some(((0..a.rank()).map(|i| a.dim(i)).collect(), a.data.iter().map(|x| *x as f64).collect(), true)),
        Value::Flts(a) => Some(((0..a.rank()).map(|i| a.dim(i)).collect(), a.data.iter().map(|x| *x as f64).collect(), false)),
        _ => None,
    }
}

fn ints_of(v: &Value) -> Option<Vec<i64>> {
    match v {
        Value::Int(i) => Some(vec![*i as i64]),
        Value::Ints(a) => Some(a.data.iter().map(|x| *x as i64).collect()),
        _ => None,
    }
}

/// `.fixed(type;x)` at compile time: the raw scaled integers of x, in the shape of x, as a `FixedBox`.
fn fixed_standin(_ip: &mut klong_core::Interp, a: &[Value]) -> Result<Value, Error> {
    let text = match a.first() {
        Some(Value::Str(s)) => s.as_str().to_string(),
        _ => return Err(Error::typ(".fixed: the type must be a string")),
    };
    let ty = parse_type(&text).map_err(|e| Error::typ(format!(".fixed: {}", e.message)))?;
    if !crate::sig::is_fixed(&ty.elem) || !ty.shape.is_empty() {
        return Err(Error::typ(".fixed: the type must be fixed<W,I>, for example \"fixed<32,16>\""));
    }
    let spec = fx::spec_of(&ty.elem);
    let bad = || Error::typ(".fixed: the value must be a number or an array of numbers");
    let x = a.get(1).ok_or_else(bad)?;
    let (shape, raw) = if let Some(fb) = fixed_box(x) {
        let s = fx::spec_of(&fb.elem);
        (fb.shape.clone(), fb.raw.iter().map(|r| fx::convert(*r, s, spec)).collect())
    } else {
        let (shape, vals, is_int) = shape_of(x).ok_or_else(bad)?;
        let ints = ints_of(x);
        let raw = match (is_int, ints) {
            (true, Some(iv)) => iv.iter().map(|v| fx::from_int(*v, spec)).collect(),
            _ => vals.iter().map(|v| fx::from_float(*v, spec)).collect(),
        };
        (shape, raw)
    };
    Ok(Value::Ext(Rc::new(klong_core::value::ExtBox(Box::new(FixedBox { elem: ty.elem, shape, raw })))))
}

/// `.float(x)` at compile time: a fixed-point value, an int, a float or an array of them, as floats.
fn float_standin(_ip: &mut klong_core::Interp, a: &[Value]) -> Result<Value, Error> {
    let bad = || Error::typ(".float: the argument must be a fixed-point number or an array of numbers");
    let x = a.first().ok_or_else(bad)?;
    if let Some(fb) = fixed_box(x) {
        let s = fx::spec_of(&fb.elem);
        let fl: Vec<f64> = fb.raw.iter().map(|r| fx::to_float(*r, s)).collect();
        return Ok(floats(&fb.shape, fl));
    }
    let (shape, vals, _) = shape_of(x).ok_or_else(bad)?;
    Ok(floats(&shape, vals))
}

fn floats(shape: &[usize], v: Vec<f64>) -> Value {
    if shape.is_empty() {
        return Value::Flt(v[0] as klong_core::value::Flt);
    }
    let d: Vec<klong_core::value::Flt> = v.iter().map(|x| *x as klong_core::value::Flt).collect();
    if shape.len() > 1 {
        let dims: Vec<u32> = shape.iter().map(|x| *x as u32).collect();
        Value::Flts(Rc::new(Arr::shaped(d, &dims)))
    } else {
        Value::flts(d)
    }
}

fn lit_value(l: &Lit) -> Option<V> {
    match l {
        Lit::Num { float, ints, flts, .. } => Some(if *float { V::AF(flts.clone()) } else { V::AI(ints.iter().map(|x| *x as i64).collect()) }),
        _ => None,
    }
}

/// A value of the interpreter as the checker is told it and as lowering reads it.
pub fn stage_value(v: Option<Value>, conv: &Conv, param: Option<&Ty>) -> StageValue {
    let Some(v) = v else { return StageValue { lit: LitVal::Undefined, value: None } };
    if let Some(fb) = fixed_box(&v) {
        let raw = if fb.shape.is_empty() { V::I(fb.raw[0]) } else { V::AI(fb.raw.clone()) };
        return StageValue { lit: LitVal::Fixed(Ty::new(&fb.elem, fb.shape.clone())), value: Some(raw) };
    }
    if let Some(t) = param {
        // a `.param` of a fixed-point type holds its default as a number
        if crate::sig::is_fixed(&t.elem) {
            let spec = fx::spec_of(&t.elem);
            let raw = match &v {
                Value::Int(i) => Some(fx::from_int(*i as i64, spec)),
                Value::Flt(f) => Some(fx::from_float(*f as f64, spec)),
                _ => None,
            };
            if let Some(r) = raw {
                return StageValue { lit: LitVal::Fixed(t.clone()), value: Some(V::I(r)) };
            }
        }
    }
    match &v {
        Value::Flt(f) => StageValue { lit: LitVal::Flt(*f as f64), value: Some(V::F(*f as f64)) },
        Value::Char(_) => StageValue { lit: LitVal::Char, value: None },
        Value::Sym(s) => StageValue { lit: LitVal::QSym(conv.syms.name(*s).to_string()), value: None },
        Value::Undefined => StageValue { lit: LitVal::Undefined, value: None },
        Value::Str(_) => StageValue { lit: LitVal::Str, value: None },
        Value::Dict(_) => StageValue { lit: LitVal::Dict, value: None },
        Value::Fn(_) | Value::Prim(_) | Value::Ext(_) => StageValue { lit: LitVal::Func, value: None },
        Value::Ints(_) | Value::Flts(_) | Value::List(_) => {
            let l = conv.literal(&v);
            let value = lit_value(&l);
            StageValue { lit: LitVal::Arr(l), value }
        }
        integer => {
            let n = integer.saturating_i128().expect("remaining value is an integer");
            StageValue { lit: LitVal::Int(n), value: Some(V::I(n.clamp(i64::MIN as i128, i64::MAX as i128) as i64)) }
        }
    }
}

/// The interpreter of stage one: strict level 2, the files of the operating system, `.fixed` evaluated to raw integers.
pub fn stage_runtime() -> Runtime<HostPlatform> {
    stage_runtime_in(&[])
}

/// `stage_runtime` with library directories searched after KLONGPATH.
pub fn stage_runtime_in(lib_dirs: &[String]) -> Runtime<HostPlatform> {
    let cfg = Config { strict: 2, stack_limit: Some(192 << 20), ..Config::default() };
    let mut rt = Runtime::new(HostPlatform::new(Console::Stdout), cfg, None);
    let path = klong_host::load_path_env();
    let mut dirs: Vec<String> = klong_host::parse_load_path(&path).collect();
    dirs.extend(lib_dirs.iter().map(|dir| klong_host::module_path(dir).into_owned()));
    rt.set_load_path(dirs);
    rt.interp.register(".fixed", WILDCARD, Rc::new(fixed_standin));
    rt.interp.register(".float", WILDCARD, Rc::new(float_standin));
    rt
}

/// Check, evaluate stage one, check again with the values, and lower.
pub fn compile_program(path: &str, text: Option<&str>, int_bits: u32, name: Option<&str>) -> Result<Compiled, Failure> {
    compile_program_with(path, text, int_bits, name, HashMap::new())
}

/// `compile_program` with host stand-ins for the externs that compile-time code calls.
pub fn compile_program_with(path: &str, text: Option<&str>, int_bits: u32, name: Option<&str>, externs: HashMap<String, klong_core::value::NativeFn>) -> Result<Compiled, Failure> {
    compile_program_in(path, text, int_bits, name, externs, &[])
}

/// `compile_program_with` where a library file `.l` loads is looked up in `lib_dirs` after KLONGPATH (and reported with the path found).
pub fn compile_program_in(path: &str, text: Option<&str>, int_bits: u32, name: Option<&str>, externs: HashMap<String, klong_core::value::NativeFn>, lib_dirs: &[String]) -> Result<Compiled, Failure> {
    let text: String = match text {
        Some(t) => t.to_string(),
        None => klong_lint::read_text(path).map_err(Failure::Read)?,
    };
    let is_file = std::fs::metadata(path).map(|m| m.is_file()).unwrap_or(false);
    let opts = Options { int_bits, lib_dirs: lib_dirs.to_vec(), ..Options::default() };
    let first = check_source(&text, path, &opts);
    if !first.diagnostics.is_empty() {
        return Err(Failure::Check(first));
    }
    let mut rt = stage_runtime_in(lib_dirs);
    for (n, f) in externs {
        let _ = rt.declarations.provide(&n, f);
    }
    let run_name = if is_file { klong_host::absolute_module_path(path) } else { path.to_string() };
    if is_file {
        rt.set_program(&run_name);
    }
    rt.run(&text, &run_name).map_err(Failure::Run)?;
    let tree = Tree::new(None);
    let conv = Conv { tree: &tree, syms: &rt.interp.syms };
    let mut values = HashMap::new();
    for g in first.globals.values() {
        let v = rt.interp.global(&g.name);
        values.insert(g.name.clone(), stage_value(v, &conv, first.params.items.iter().find(|(k, _)| *k == g.name).map(|(_, t)| t)));
    }
    let opts = Options { int_bits, lib_dirs: lib_dirs.to_vec(), globals: values.iter().map(|(k, v)| (k.clone(), v.lit.clone())).collect(), ..Options::default() };
    let report = check_source(&text, path, &opts);
    if !report.diagnostics.is_empty() {
        return Err(Failure::Check(report));
    }
    let pname = name.map(String::from).unwrap_or_else(|| c_prefix(path));
    match lower(&report, &values, &pname, int_bits) {
        Ok(program) => Ok(Compiled { report, values, program }),
        Err(f) => Err(Failure::Lower(f, report)),
    }
}

/// The body of `kgpy check --dump-ir FILE...`: the typed IR of each program. Returns 0, 1 (outside the profile or failing at compile
/// time) or 2 (a file cannot be read).
pub fn dump_ir_main(files: &[String], int_bits: u32, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    dump_ir_main_in(files, int_bits, &[], out, err)
}

/// `dump_ir_main` with library directories.
pub fn dump_ir_main_in(files: &[String], int_bits: u32, lib_dirs: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let mut status = 0;
    for path in files {
        match compile_program_in(path, None, int_bits, None, HashMap::new(), lib_dirs) {
            Ok(c) => {
                let _ = out.write_all(dump(&c.program).as_bytes());
            }
            Err(Failure::Read(m)) => {
                let _ = writeln!(err, "{}: cannot read: {}", path, m);
                status = status.max(2);
            }
            Err(f) => {
                for t in f.render() {
                    let _ = writeln!(err, "{}", t);
                }
                status = 1;
            }
        }
    }
    status
}

// ---------------------------------------------------------------------------
// compile c
// ---------------------------------------------------------------------------

/// The runtime header every compiled program includes (`klong_rt.h`), shipped with the tool.
pub const RUNTIME_HEADER: &str = include_str!("../klong_rt.h");

fn io_text(e: &std::io::Error) -> String {
    let t = e.to_string();
    match t.find(" (os error") {
        Some(p) => t[..p].to_string(),
        None => t,
    }
}

fn py_join(dir: &str, name: &str) -> String {
    klong_lint::recover::py_join(dir, name)
}

/// What `emit_program` of compile.py gives: the compiled program, the C and the report.
pub struct Emitting {
    pub compiled: Compiled,
    pub emitted: crate::emit_c::Emitted,
}

pub enum EmitFailure {
    Compile(Failure),
    Emit(crate::emit_c::EmitError, Report),
    Io(String),
}

impl EmitFailure {
    pub fn render(&self, path: &str) -> (Vec<String>, i32) {
        match self {
            EmitFailure::Compile(Failure::Read(m)) => (vec![format!("{}: cannot read: {}", path, m)], 2),
            EmitFailure::Compile(f) => (f.render(), 1),
            EmitFailure::Io(m) => (vec![format!("{}: cannot read: {}", path, m)], 2),
            EmitFailure::Emit(crate::emit_c::EmitError::Value(m), _) => (vec![format!("{}: {}", path, m)], 1),
            EmitFailure::Emit(crate::emit_c::EmitError::Unsupported(m), _) => (vec![format!("{}: {}", path, m)], 1),
            EmitFailure::Emit(crate::emit_c::EmitError::Static(msg, hint, span, src), r) => {
                let d = Diag { rule: "extern", span: *span, src: *src, message: msg.clone(), hint: Some(hint.clone()), function: None };
                (vec![render(&d, r)], 1)
            }
        }
    }
}

/// Compile a program to C. With `out_dir`, writes `<prefix>.c`, `<prefix>.h` and `klong_rt.h` there.
pub fn emit_program(path: &str, out_dir: Option<&str>, text: Option<&str>, int_bits: u32, float_bits: u32, line_directives: bool, prefix: Option<&str>, hls: Option<crate::emit_c::HlsOptions>) -> Result<Emitting, EmitFailure> {
    emit_program_in(path, out_dir, text, int_bits, float_bits, line_directives, prefix, hls, &[])
}

/// `emit_program` with library directories (see `compile_program_in`).
#[allow(clippy::too_many_arguments)]
pub fn emit_program_in(path: &str, out_dir: Option<&str>, text: Option<&str>, int_bits: u32, float_bits: u32, line_directives: bool, prefix: Option<&str>, hls: Option<crate::emit_c::HlsOptions>, lib_dirs: &[String]) -> Result<Emitting, EmitFailure> {
    let compiled = compile_program_in(path, text, int_bits, prefix, HashMap::new(), lib_dirs).map_err(EmitFailure::Compile)?;
    let emitted = match crate::emit_c::emit(&compiled.program, &compiled.report, prefix, float_bits, line_directives, hls) {
        Ok(e) => e,
        Err(e) => return Err(EmitFailure::Emit(e, compiled.report)),
    };
    if let Some(d) = out_dir {
        write_files(d, &[(format!("{}.c", emitted.prefix), emitted.c.clone()), (format!("{}.h", emitted.prefix), emitted.h.clone()), ("klong_rt.h".to_string(), RUNTIME_HEADER.to_string())]).map_err(EmitFailure::Io)?;
    }
    Ok(Emitting { compiled, emitted })
}

pub fn write_files(dir: &str, files: &[(String, String)]) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| io_text(&e))?;
    for (name, text) in files {
        std::fs::write(std::path::Path::new(dir).join(name), text).map_err(|e| io_text(&e))?;
    }
    Ok(())
}

/// The body of `kgpy compile c FILE... -o DIR` (and of `--dump-ir`).
#[allow(clippy::too_many_arguments)]
pub fn emit_main(files: &[String], out_dir: Option<&str>, int_bits: u32, float_bits: u32, line_directives: bool, prefix: Option<&str>, dump_ir: bool, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    emit_main_in(files, out_dir, int_bits, float_bits, line_directives, prefix, dump_ir, &[], out, err)
}

/// `emit_main` with library directories.
#[allow(clippy::too_many_arguments)]
pub fn emit_main_in(files: &[String], out_dir: Option<&str>, int_bits: u32, float_bits: u32, line_directives: bool, prefix: Option<&str>, dump_ir: bool, lib_dirs: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let mut status = 0;
    if prefix.is_some() && files.len() > 1 {
        let _ = writeln!(err, "--prefix names one program: give one FILE");
        return 2;
    }
    for path in files {
        let res = match emit_program_in(path, Some(out_dir.unwrap_or(".")), None, int_bits, float_bits, line_directives, prefix, None, lib_dirs) {
            Ok(r) => r,
            Err(f) => {
                let (lines, st) = f.render(path);
                for l in lines {
                    let _ = writeln!(err, "{}", l);
                }
                status = if st == 2 { status.max(2) } else { 1 };
                continue;
            }
        };
        if dump_ir {
            let _ = out.write_all(dump(&res.compiled.program).as_bytes());
        }
        let where_ = out_dir.unwrap_or(".");
        let pfx = &res.emitted.prefix;
        let _ = writeln!(out, "{}: wrote {}, {}.h and klong_rt.h", path, py_join(where_, &format!("{}.c", pfx)), pfx);
        let _ = writeln!(out, "{}", res.emitted.report_text());
    }
    status
}

const COMPILE_C_HELP: &str = "\
Compile FILEs of the static profile to C99 (<name>.c, <name>.h, klong_rt.h) in
the directory given by -o and print the size report.

positional arguments:
  FILE                  the programs to compile

options:
  -h, --help            show this help message and exit
  -o DIR, --output DIR  the directory to write to (default: .)
  --int64               kg_int is 64 bits wide (the default is 32)
  --float64             kg_float is double (the default is float)
  --line-directives     emit #line so a debugger steps through the Klong
                        source
  --prefix NAME         the C prefix of the public names (default: the file
                        name)
  --dump-ir             evaluate the compile-time definitions and print the
                        typed IR
";

pub fn compile_c_spec(prog: &str) -> crate::argp::Spec {
    use crate::argp::{Opt, Spec};
    let mut s = Spec {
        prog: prog.to_string(),
        opts: vec![
            Opt { short: Some("-o"), long: "--output", metavar: Some("DIR"), int: false },
            Opt { short: None, long: "--int64", metavar: None, int: false },
            Opt { short: None, long: "--float64", metavar: None, int: false },
            Opt { short: None, long: "--line-directives", metavar: None, int: false },
            Opt { short: None, long: "--prefix", metavar: Some("NAME"), int: false },
            Opt { short: None, long: "--dump-ir", metavar: None, int: false },
        ],
        positional: "FILE [FILE ...]",
        help: String::new(),
    };
    s.help = format!("{}\n{}", crate::argp::usage(&s), COMPILE_C_HELP);
    s
}

/// `kg compile c ...`: `args` follow the words `compile c`.
pub fn compile_c_cli(prog: &str, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let spec = compile_c_spec(prog);
    let p = match crate::argp::parse(&spec, args, out, err) {
        crate::argp::Outcome::Run(p) => p,
        crate::argp::Outcome::Exit(c) => return c,
    };
    emit_main(&p.files, p.get("--output").map(|s| s.as_str()), if p.flag("--int64") { 64 } else { 32 }, if p.flag("--float64") { 64 } else { 32 }, p.flag("--line-directives"), p.get("--prefix").map(|s| s.as_str()), p.flag("--dump-ir"), out, err)
}

const COMPILE_WASM_HELP: &str = "\
Compile FILEs of the static profile to WebAssembly (<name>.wasm, <name>.mjs)
via freestanding C99 in the directory given by -o.

positional arguments:
  FILE                  the programs to compile

options:
  -h, --help            show this help message and exit
  -o DIR, --output DIR  the directory to write to (default: .)
  --int64               kg_int is 64 bits wide (the default is 32)
  --float64             kg_float is double (the default is float)
  --prefix NAME         the C prefix of the public names (default: the file
                        name)
  --emit-only           write the freestanding C99 and .mjs loader without
                        invoking clang/wasm-ld
";

pub fn compile_wasm_spec(prog: &str) -> crate::argp::Spec {
    use crate::argp::{Opt, Spec};
    let mut s = Spec {
        prog: prog.to_string(),
        opts: vec![
            Opt { short: Some("-o"), long: "--output", metavar: Some("DIR"), int: false },
            Opt { short: None, long: "--int64", metavar: None, int: false },
            Opt { short: None, long: "--float64", metavar: None, int: false },
            Opt { short: None, long: "--prefix", metavar: Some("NAME"), int: false },
            Opt { short: None, long: "--emit-only", metavar: None, int: false },
        ],
        positional: "FILE [FILE ...]",
        help: String::new(),
    };
    s.help = format!("{}\n{}", crate::argp::usage(&s), COMPILE_WASM_HELP);
    s
}

fn supports_wasm32(cc: &str) -> bool {
    let Ok(out) = std::process::Command::new(cc).arg("--print-targets").output() else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines().any(|l| l.split_whitespace().any(|tok| tok == "wasm32"))
}

fn find_wasm_cc() -> Result<String, String> {
    if let Ok(cc) = std::env::var("KLONG_WASM_CC") {
        let cc = cc.trim().to_string();
        if !cc.is_empty() {
            if supports_wasm32(&cc) {
                return Ok(cc);
            }
            return Err(format!("KLONG_WASM_CC=`{}` does not support `--target=wasm32`", cc));
        }
    }
    let candidates = [
        "clang",
        "/opt/homebrew/opt/llvm/bin/clang",
        "/usr/local/opt/llvm/bin/clang",
        "clang-21",
        "clang-20",
        "clang-19",
        "clang-18",
        "clang-17",
    ];
    for cand in candidates {
        if supports_wasm32(cand) {
            return Ok(cand.to_string());
        }
    }
    Err("no clang with `wasm32` target support found (checked KLONG_WASM_CC, clang, /opt/homebrew/opt/llvm/bin/clang, /usr/local/opt/llvm/bin/clang, clang-21..17); install LLVM (`brew install llvm lld` on macOS, `apt install clang lld` on Linux), set KLONG_WASM_CC, or pass --emit-only".to_string())
}

fn is_executable_file(path: &std::path::Path) -> bool {
    path.is_file()
}

fn find_wasm_ld(cc: &str) -> Option<String> {
    if let Ok(ld) = std::env::var("KLONG_WASM_LD") {
        let ld = ld.trim();
        if !ld.is_empty() {
            return Some(ld.to_string());
        }
    }
    // Check sibling directory of `cc` first (e.g. /usr/bin/wasm-ld or /opt/homebrew/opt/llvm/bin/wasm-ld)
    if let Some(parent) = std::path::Path::new(cc).parent().filter(|p| !p.as_os_str().is_empty()) {
        let sibling = parent.join("wasm-ld");
        if is_executable_file(&sibling) {
            return Some(sibling.to_string_lossy().into_owned());
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("wasm-ld");
            if is_executable_file(&cand) {
                return Some(cand.to_string_lossy().into_owned());
            }
        }
    }
    for fixed in [
        "/opt/homebrew/opt/lld/bin/wasm-ld",
        "/opt/homebrew/opt/llvm/bin/wasm-ld",
        "/usr/local/opt/lld/bin/wasm-ld",
        "/usr/local/opt/llvm/bin/wasm-ld",
    ] {
        if is_executable_file(std::path::Path::new(fixed)) {
            return Some(fixed.to_string());
        }
    }
    // Fall back to rustup's bundled gcc-ld/wasm-ld if present
    let rustup_home = std::env::var_os("RUSTUP_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".rustup")));
    if let Some(rh) = rustup_home {
        let tc_dir = rh.join("toolchains");
        if let Ok(entries) = std::fs::read_dir(tc_dir) {
            let mut dirs: Vec<std::path::PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort_by_key(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                (!name.starts_with("stable"), name.to_string())
            });
            for tc in dirs {
                let rustlib = tc.join("lib").join("rustlib");
                if let Ok(hosts) = std::fs::read_dir(rustlib) {
                    for host in hosts.flatten() {
                        let ld = host.path().join("bin").join("gcc-ld").join("wasm-ld");
                        if is_executable_file(&ld) {
                            return Some(ld.to_string_lossy().into_owned());
                        }
                    }
                }
            }
        }
    }
    None
}

fn wasm_elem_kind(elem: &str, int_bits: u32, float_bits: u32) -> &'static str {
    if elem == "float" {
        if float_bits == 64 { "f64" } else { "f32" }
    } else if crate::sig::is_fixed(elem) {
        if fx::spec_of(elem).w <= 32 { "i32" } else { "i64" }
    } else if int_bits == 64 {
        "i64"
    } else {
        "i32"
    }
}

fn js_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn render_wasm_mjs_with_bits(prog: &Program, pfx: &str, int_bits: u32, float_bits: u32) -> String {
    let extern_names: Vec<String> = prog.externs.iter().map(|x| js_escape(&x.c_symbol)).collect();
    let mut param_meta: Vec<String> = Vec::new();
    for g in prog.globals.iter().filter(|g| g.param) {
        let cid = c_identifier(&g.name);
        let kind = wasm_elem_kind(&g.ty.elem, int_bits, float_bits);
        param_meta.push(format!("{{ name: {}, cName: {}, kind: {} }}", js_escape(&g.name), js_escape(&cid), js_escape(kind)));
    }
    let mut entry_meta: Vec<String> = Vec::new();
    for e in &prog.entries {
        let sig = &e.decl.signature;
        let mut pspecs: Vec<String> = Vec::new();
        for (name, ty) in e.f.param_names.iter().zip(&sig.params) {
            let len: usize = if ty.shape.is_empty() { 1 } else { ty.shape.iter().product() };
            let kind = wasm_elem_kind(&ty.elem, int_bits, float_bits);
            let shape_str = ty.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ");
            pspecs.push(format!(
                "{{ name: {}, kind: {}, shape: [{}], len: {} }}",
                js_escape(name),
                js_escape(kind),
                shape_str,
                len
            ));
        }
        let r = &sig.result;
        let rkind = if r.elem == "void" { "void" } else { wasm_elem_kind(&r.elem, int_bits, float_bits) };
        let rlen: usize = if r.elem == "void" { 0 } else if r.shape.is_empty() { 1 } else { r.shape.iter().product() };
        let rshape = r.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ");
        entry_meta.push(format!(
            "{{ name: {}, cName: {}, params: [{}], result: {{ kind: {}, shape: [{}], len: {} }} }}",
            js_escape(&e.decl.name),
            js_escape(&e.c_name),
            pspecs.join(", "),
            js_escape(rkind),
            rshape,
            rlen
        ));
    }
    format!(
        r#"// Generated by kg compile wasm for {pfx}
export const META = {{
  prefix: {pfx_json},
  intBits: {int_bits},
  floatBits: {float_bits},
  externs: [{externs}],
  params: [{params}],
  entries: [{entries}],
}};

async function readWasmBytes(bytesOrUrl) {{
  if (bytesOrUrl instanceof Uint8Array) return bytesOrUrl;
  if (bytesOrUrl instanceof ArrayBuffer) return new Uint8Array(bytesOrUrl);
  if (typeof bytesOrUrl === "string" || bytesOrUrl instanceof URL) {{
    if (typeof process !== "undefined" && process.versions && process.versions.node) {{
      const isFileUrl = bytesOrUrl instanceof URL && bytesOrUrl.protocol === "file:";
      const isPlainPath = typeof bytesOrUrl === "string" && !/^https?:/i.test(bytesOrUrl);
      if (isFileUrl || isPlainPath) {{
        const {{ readFile }} = await import("node:fs/promises");
        return new Uint8Array(await readFile(bytesOrUrl));
      }}
    }}
    const res = await fetch(bytesOrUrl);
    if (!res.ok) throw new Error(`failed to fetch WASM (${{res.status}}): ${{bytesOrUrl}}`);
    return new Uint8Array(await res.arrayBuffer());
  }}
  throw new TypeError("loadWasm expects a Uint8Array, ArrayBuffer, URL, or file path");
}}

export async function loadWasm(bytesOrUrl, imports = {{}}) {{
  const bytes = await readWasmBytes(bytesOrUrl);
  const {{ instance }} = await WebAssembly.instantiate(bytes, imports);
  return instance.exports;
}}

function viewFor(kind, buffer, ptr, len) {{
  switch (kind) {{
    case "f64": return new Float64Array(buffer, ptr, len);
    case "f32": return new Float32Array(buffer, ptr, len);
    case "i64": return new BigInt64Array(buffer, ptr, len);
    case "i32": return new Int32Array(buffer, ptr, len);
    default: throw new Error(`unsupported element kind: ${{kind}}`);
  }}
}}

function elemBytes(kind) {{
  return (kind === "f64" || kind === "i64") ? 8 : 4;
}}

export function createInstance(exports) {{
  const prefix = META.prefix;
  const initFn = exports[`${{prefix}}_wasm_init`];
  const allocFn = exports[`${{prefix}}_wasm_alloc`];
  const resetFn = exports[`${{prefix}}_wasm_reset`];
  if (typeof initFn === "function") initFn();
  const api = {{
    exports,
    memory: exports.memory,
    init() {{
      if (typeof initFn === "function") initFn();
    }},
    reset() {{
      if (typeof resetFn === "function") resetFn();
    }},
  }};
  for (const param of META.params) {{
    const fn = exports[`${{prefix}}_wasm_set_${{param.cName}}`];
    if (typeof fn === "function") {{
      api[`set_${{param.cName}}`] = (v) => fn(param.kind === "i64" ? BigInt(v) : Number(v));
    }}
  }}
  for (const entry of META.entries) {{
    const fn = exports[`${{prefix}}_wasm_${{entry.cName}}`];
    if (typeof fn !== "function") continue;
    api[entry.cName] = (...rawArgs) => {{
      if (rawArgs.length !== entry.params.length) {{
        throw new Error(`${{entry.cName}} expected ${{entry.params.length}} arguments, got ${{rawArgs.length}}`);
      }}
      const hasArrays = entry.params.some((p) => p.shape.length > 0) || entry.result.shape.length > 0;
      if (hasArrays && typeof resetFn === "function") resetFn();
      const cArgs = [];
      for (let i = 0; i < entry.params.length; i++) {{
        const spec = entry.params[i];
        const val = rawArgs[i];
        if (spec.shape.length > 0) {{
          if (typeof allocFn !== "function") throw new Error("missing wasm alloc helper");
          if (val.length !== spec.len) {{
            throw new Error(`${{entry.cName}} arg ${{spec.name}} expected length ${{spec.len}}, got ${{val.length}}`);
          }}
          const ptr = allocFn(spec.len * elemBytes(spec.kind));
          const view = viewFor(spec.kind, exports.memory.buffer, ptr, spec.len);
          if (spec.kind === "i64") {{
            for (let j = 0; j < spec.len; j++) view[j] = BigInt(val[j]);
          }} else {{
            view.set(val);
          }}
          cArgs.push(ptr);
        }} else {{
          cArgs.push(spec.kind === "i64" ? BigInt(val) : Number(val));
        }}
      }}
      let outPtr = 0;
      if (entry.result.shape.length > 0) {{
        if (typeof allocFn !== "function") throw new Error("missing wasm alloc helper");
        outPtr = allocFn(entry.result.len * elemBytes(entry.result.kind));
        cArgs.push(outPtr);
      }}
      const ret = fn(...cArgs);
      let out;
      if (entry.result.shape.length > 0) {{
        out = viewFor(entry.result.kind, exports.memory.buffer, outPtr, entry.result.len).slice();
      }} else if (entry.result.kind !== "void") {{
        out = ret;
      }}
      if (hasArrays && typeof resetFn === "function") resetFn();
      return out;
    }};
  }}
  return api;
}}

export async function instantiate(bytesOrUrl, imports = {{}}) {{
  const exports = await loadWasm(bytesOrUrl, imports);
  return createInstance(exports);
}}
"#,
        pfx = pfx,
        pfx_json = js_escape(pfx),
        int_bits = int_bits,
        float_bits = float_bits,
        externs = extern_names.join(", "),
        params = param_meta.join(", "),
        entries = entry_meta.join(", "),
    )
}

/// `kg compile wasm ...`: `args` follow the words `compile wasm`.
pub fn compile_wasm_cli(prog: &str, args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let spec = compile_wasm_spec(prog);
    let p = match crate::argp::parse(&spec, args, out, err) {
        crate::argp::Outcome::Run(p) => p,
        crate::argp::Outcome::Exit(c) => return c,
    };
    let out_dir = p.get("--output").map(|s| s.as_str());
    let int_bits = if p.flag("--int64") { 64 } else { 32 };
    let float_bits = if p.flag("--float64") { 64 } else { 32 };
    let prefix = p.get("--prefix").map(|s| s.as_str());
    let emit_only = p.flag("--emit-only");
    if p.files.is_empty() {
        let _ = writeln!(err, "{}: no input files", prog);
        return 2;
    }
    if prefix.is_some() && p.files.len() > 1 {
        let _ = writeln!(err, "--prefix names one program: give one FILE");
        return 2;
    }
    let where_ = out_dir.unwrap_or(".");
    let mut status = 0;
    for path in &p.files {
        let res = match emit_program_in(path, Some(where_), None, int_bits, float_bits, false, prefix, None, &[]) {
            Ok(r) => r,
            Err(f) => {
                let (lines, st) = f.render(path);
                for l in lines {
                    let _ = writeln!(err, "{}", l);
                }
                status = if st == 2 { status.max(2) } else { 1 };
                continue;
            }
        };
        let pfx = &res.emitted.prefix;
        let h_path = py_join(where_, &format!("{}.h", pfx));
        let c_path = py_join(where_, &format!("{}.c", pfx));
        let wasm_path = py_join(where_, &format!("{}.wasm", pfx));
        let mjs_path = py_join(where_, &format!("{}.mjs", pfx));
        let mut wasm_h = res.emitted.h.clone();
        if !res.compiled.program.externs.is_empty() {
            let mut seen_syms = std::collections::HashSet::new();
            for x in &res.compiled.program.externs {
                if !seen_syms.insert(x.c_symbol.clone()) {
                    continue;
                }
                let marker = format!(" /* Klong name {}:", x.name);
                let mut updated = Vec::new();
                for line in wasm_h.lines() {
                    if line.contains(&marker) && !line.starts_with("KG_IMPORT(") {
                        updated.push(format!("KG_IMPORT(\"env\", \"{}\") {}", x.c_symbol, line));
                    } else {
                        updated.push(line.to_string());
                    }
                }
                wasm_h = updated.join("\n");
                if !wasm_h.ends_with('\n') {
                    wasm_h.push('\n');
                }
            }
            if let Err(e) = std::fs::write(&h_path, &wasm_h) {
                let _ = writeln!(err, "{}: failed to write {}: {}", prog, h_path, e);
                status = 1;
                continue;
            }
        }
        let shim = crate::emit_c::emit_wasm_shim(&res.compiled.program, pfx);
        let full_c = format!("{}{}", res.emitted.c, shim);
        if let Err(e) = std::fs::write(&c_path, full_c) {
            let _ = writeln!(err, "{}: failed to write {}: {}", prog, c_path, e);
            status = 1;
            continue;
        }
        let loader = render_wasm_mjs_with_bits(&res.compiled.program, pfx, int_bits, float_bits);
        if let Err(e) = std::fs::write(&mjs_path, loader) {
            let _ = writeln!(err, "{}: failed to write {}: {}", prog, mjs_path, e);
            status = 1;
            continue;
        }
        let _ = writeln!(out, "{}: wrote {}, {}.h, klong_rt.h and {}", path, c_path, pfx, mjs_path);
        if emit_only {
            continue;
        }
        let cc = match find_wasm_cc() {
            Ok(c) => c,
            Err(msg) => {
                let _ = writeln!(err, "{}: {}", prog, msg);
                status = 1;
                continue;
            }
        };
        let mut cmd_args: Vec<String> = vec![
            "--target=wasm32".to_string(),
            "-std=c99".to_string(),
            "-ffreestanding".to_string(),
            "-fno-builtin".to_string(),
            "-nostdlib".to_string(),
            "-O2".to_string(),
            "-DKG_FREESTANDING".to_string(),
            "-DKG_WASM_EXPORTS".to_string(),
            "-Wl,--no-entry".to_string(),
            "-Wl,--export-all".to_string(),
        ];
        if !res.compiled.report.externs.items.is_empty() {
            cmd_args.push("-Wl,--allow-undefined".to_string());
        }
        if let Some(ld) = find_wasm_ld(&cc) {
            cmd_args.push(format!("-fuse-ld={}", ld));
        }
        cmd_args.extend(["-I".to_string(), where_.to_string(), c_path.clone(), "-o".to_string(), wasm_path.clone()]);
        let compiled = std::process::Command::new(&cc).args(&cmd_args).output();
        match compiled {
            Ok(o) if o.status.success() => {
                let _ = writeln!(out, "{}: compiled {}", path, wasm_path);
            }
            Ok(o) => {
                let stderr = String::from_utf8_lossy(&o.stderr);
                let _ = writeln!(
                    err,
                    "{}: wasm32 link with `{}` failed (install LLVM with wasm-ld or set KLONG_WASM_CC, or pass --emit-only):\n{}",
                    prog,
                    cc,
                    stderr.trim()
                );
                status = 1;
            }
            Err(e) => {
                let _ = writeln!(
                    err,
                    "{}: failed to run `{}` (install LLVM with wasm-ld or set KLONG_WASM_CC, or pass --emit-only): {}",
                    prog, cc, e
                );
                status = 1;
            }
        }
    }
    status
}

#[cfg(test)]
mod wasm_tests {
    use super::*;

    #[test]
    fn wasm_shim_and_mjs_include_exports_and_load_wasm() {
        let src = "buf::[0.0 0.0 0.0 0.0]\npos::0\nstep::{buf::buf:=x,pos;pos::(pos+1)!#buf;(+/buf)%#buf}\n.entry(\"step\";\"float -> float\")\n";
        let compiled = compile_program("mavg.kg", Some(src), 32, Some("mavg"))
            .unwrap_or_else(|e| panic!("{}", e.render().join("\n")));
        let shim = crate::emit_c::emit_wasm_shim(&compiled.program, "mavg");
        assert!(shim.contains("KG_WASM_EXPORTS"));
        assert!(shim.contains("mavg_wasm_init"));
        assert!(shim.contains("mavg_wasm_step"));
        let mjs = render_wasm_mjs_with_bits(&compiled.program, "mavg", 32, 32);
        assert!(mjs.contains("export async function loadWasm"));
        assert!(mjs.contains("export function createInstance"));
        assert!(mjs.contains("export async function instantiate"));
        assert!(mjs.contains("cName: \"step\""));
    }

    #[test]
    fn wasm_shim_handles_array_entry_and_params() {
        let src = ".param(\"gain\";\"float\";2.0)\nrun::{gain*x}\n.entry(\"run\";\"float[4] -> float[4]\")\n";
        let compiled = compile_program("vec.kg", Some(src), 32, Some("vec"))
            .unwrap_or_else(|e| panic!("{}", e.render().join("\n")));
        let shim = crate::emit_c::emit_wasm_shim(&compiled.program, "vec");
        assert!(shim.contains("vec_wasm_set_gain"));
        assert!(shim.contains("vec_wasm_run(const kg_float *x, kg_float *out)"));
        let mjs = render_wasm_mjs_with_bits(&compiled.program, "vec", 32, 32);
        assert!(mjs.contains("cName: \"gain\""));
        assert!(mjs.contains("shape: [4], len: 4"));
    }
}
