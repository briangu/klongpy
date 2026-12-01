//! Printing: byte for byte what `klongpy/writer.py` prints.
use alloc::string::String;
use alloc::rc::Rc;
use core::cell::RefCell;
use core::fmt::Write;

use crate::sym::Interner;
use crate::tree::Node;
use crate::value::{Dict, Flt, Func, Value, WILDCARD};

/// A float as Python's `repr` prints it: the shortest digits that read back as the same
/// number, in exponent form when the decimal exponent is below -4 or at least 16.
/// Where formatted text goes: a `String`, or [`Checked`], which stops at the first failed
/// allocation instead of aborting (the text of a value is sized by data).
pub trait Sink: core::fmt::Write {
    fn push(&mut self, c: char);
    fn push_str(&mut self, s: &str);
    /// Whether further writes are impossible (for example, after allocation fails).
    fn failed(&self) -> bool {
        false
    }
    /// Record an allocation failure encountered outside `push`/`push_str`.
    fn oom(&mut self) {}
    /// The value nests too deeply to print or contains a dictionary cycle.
    fn too_deep(&mut self) {}
}

impl Sink for String {
    fn push(&mut self, c: char) {
        String::push(self, c)
    }
    fn push_str(&mut self, s: &str) {
        String::push_str(self, s)
    }
}

#[derive(Default)]
pub struct Checked {
    pub text: String,
    pub oom: bool,
    pub deep: bool,
}

impl Sink for Checked {
    fn failed(&self) -> bool {
        self.oom
    }
    fn push(&mut self, c: char) {
        if !self.oom && self.text.try_reserve(4).is_ok() {
            self.text.push(c);
        } else {
            self.oom = true;
        }
    }
    fn push_str(&mut self, s: &str) {
        if !self.oom && self.text.try_reserve(s.len()).is_ok() {
            self.text.push_str(s);
        } else {
            self.oom = true;
        }
    }
    fn too_deep(&mut self) {
        self.deep = true;
    }
    fn oom(&mut self) {
        self.oom = true;
    }
}

impl core::fmt::Write for Checked {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        Sink::push_str(self, s);
        Ok(())
    }
}

/// The text of a value, or a `memory` error.
pub fn format_value(syms: &Interner, v: &Value, display: bool) -> crate::error::Result<String> {
    let mut out = Checked::default();
    write_value(syms, v, display, &mut out);
    if out.oom {
        return Err(crate::error::Error::memory());
    }
    if out.deep {
        return Err(crate::value::too_deep());
    }
    Ok(out.text)
}

/// HOST: print floats as float32 does (the shortest text that reads back as the same float32): what a torch backend shows.
#[cfg(feature = "host")]
pub static FLOAT32_DISPLAY: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub fn write_float<S: Sink>(f: Flt, out: &mut S) {
    if f.is_nan() {
        out.push_str("nan");
        return;
    }
    if f.is_infinite() {
        out.push_str(if f < 0.0 { "-inf" } else { "inf" });
        return;
    }
    if f.is_sign_negative() {
        out.push('-');
    }
    let a = if f.is_sign_negative() { -f } else { f };
    // `{:e}` gives the shortest round-trip digits: "d.ddde-7", "1e16", "0e0".
    let mut buf = Small::new();
    #[cfg(feature = "host")]
    let narrow = FLOAT32_DISPLAY.load(core::sync::atomic::Ordering::Relaxed) && (a as f32).is_finite() && (a == 0.0 || (a as f32) != 0.0);
    #[cfg(not(feature = "host"))]
    let narrow = false;
    if narrow {
        let _ = write!(buf, "{:e}", a as f32);
    } else {
        let _ = write!(buf, "{:e}", a);
    }
    let s = buf.as_str();
    let (mant, exp) = match s.split_once('e') {
        Some((m, e)) => (m, e.parse::<i32>().unwrap_or(0)),
        None => (s, 0),
    };
    let mut digits = Small::new();
    for c in mant.chars() {
        if c != '.' {
            let _ = digits.write_char(c);
        }
    }
    let d = digits.as_str();
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let int_len = exp as usize + 1;
            if d.len() <= int_len {
                out.push_str(d);
                for _ in d.len()..int_len {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&d[..int_len]);
                out.push('.');
                out.push_str(&d[int_len..]);
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-exp - 1) {
                out.push('0');
            }
            out.push_str(d);
        }
    } else {
        out.push_str(&d[..1]);
        if d.len() > 1 {
            out.push('.');
            out.push_str(&d[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let e = exp.unsigned_abs();
        if e < 10 {
            out.push('0');
        }
        let _ = write!(out, "{}", e);
    }
}

/// A fixed buffer for formatting one number without the heap.
struct Small {
    buf: [u8; 40],
    len: usize,
}

impl Small {
    fn new() -> Small {
        Small { buf: [0; 40], len: 0 }
    }
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl Write for Small {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let b = s.as_bytes();
        if self.len + b.len() > self.buf.len() {
            return Err(core::fmt::Error);
        }
        self.buf[self.len..self.len + b.len()].copy_from_slice(b);
        self.len += b.len();
        Ok(())
    }
}

/// A function prints as its arity: `:nilad :monad :dyad :triad`, then `:fn/N` for four or more.
pub fn write_arity<S: Sink>(arity: u8, out: &mut S) {
    match arity {
        0 => out.push_str(":nilad"),
        1 => out.push_str(":monad"),
        2 => out.push_str(":dyad"),
        3 => out.push_str(":triad"),
        n => {
            out.push_str(":fn/");
            let _ = write!(out, "{}", n);
        }
    }
}

/// The printed form of a value. `display` is what `.d` and `.p` use for strings and chars
/// (no quotes).
pub fn write_value<S: Sink>(syms: &Interner, v: &Value, display: bool, out: &mut S) {
    if !write_at(syms, v, display, out, 0, None) && !out.failed() {
        out.too_deep();
    }
}

struct DictAncestor<'a> {
    dict: &'a Rc<RefCell<Dict>>,
    parent: Option<&'a DictAncestor<'a>>,
}

fn write_ints_at<S: Sink>(data: &[crate::value::Int], len: usize, row_dims: &[u32], out: &mut S, depth: u32) -> bool {
    if out.failed() || depth > crate::value::max_nest() {
        return false;
    }
    out.push('[');
    if let Some((&sub_len, sub_dims)) = row_dims.split_first() {
        let inner: usize = sub_dims.iter().map(|&d| d as usize).product();
        let stride = (sub_len as usize).saturating_mul(inner);
        for i in 0..len {
            if i > 0 {
                out.push(' ');
            }
            let start = i * stride;
            if out.failed() || !write_ints_at(&data[start..start + stride], sub_len as usize, sub_dims, out, depth + 1) {
                out.push(']');
                return false;
            }
        }
    } else {
        for (i, &x) in data.iter().take(len).enumerate() {
            if i > 0 {
                out.push(' ');
            }
            if out.failed() {
                out.push(']');
                return false;
            }
            let _ = write!(out, "{}", x);
        }
    }
    out.push(']');
    !out.failed()
}

fn write_flts_at<S: Sink>(data: &[Flt], len: usize, row_dims: &[u32], out: &mut S, depth: u32) -> bool {
    if out.failed() || depth > crate::value::max_nest() {
        return false;
    }
    out.push('[');
    if let Some((&sub_len, sub_dims)) = row_dims.split_first() {
        let inner: usize = sub_dims.iter().map(|&d| d as usize).product();
        let stride = (sub_len as usize).saturating_mul(inner);
        for i in 0..len {
            if i > 0 {
                out.push(' ');
            }
            let start = i * stride;
            if out.failed() || !write_flts_at(&data[start..start + stride], sub_len as usize, sub_dims, out, depth + 1) {
                out.push(']');
                return false;
            }
        }
    } else {
        for (i, &x) in data.iter().take(len).enumerate() {
            if i > 0 {
                out.push(' ');
            }
            if out.failed() {
                out.push(']');
                return false;
            }
            write_float(x, out);
        }
    }
    out.push(']');
    !out.failed()
}

fn write_at<S: Sink>(syms: &Interner, v: &Value, display: bool, out: &mut S, depth: u32, ancestor: Option<&DictAncestor<'_>>) -> bool {
    if out.failed() {
        return false;
    }
    match v {
        Value::Undefined => out.push_str(":undefined"),
        Value::Int(i) => {
            let _ = write!(out, "{}", i);
        }
        Value::Flt(f) => write_float(*f, out),
        #[cfg(feature = "bigint")]
        Value::Big(b) => match crate::big::try_text(b) {
            Ok(s) => out.push_str(&s),
            Err(_) => {
                out.oom();
                return false;
            }
        },
        Value::Sym(s) => {
            if !display {
                out.push(':');
            }
            out.push_str(syms.name(*s));
        }
        Value::Char(c) => {
            if !display {
                out.push_str("0c");
            }
            out.push(*c);
        }
        Value::Str(s) => {
            if display {
                out.push_str(s.as_str());
            } else {
                // a quote inside the string is written twice
                out.push('"');
                if out.failed() {
                    return false;
                }
                let mut rest = s.as_str();
                while let Some(i) = rest.find('"') {
                    out.push_str(&rest[..=i]);
                    out.push('"');
                    if out.failed() {
                        return false;
                    }
                    rest = &rest[i + 1..];
                }
                out.push_str(rest);
                out.push('"');
            }
        }
        Value::Ints(a) => return write_ints_at(&a.data, a.len(), a.row_dims(), out, depth),
        Value::Flts(a) => return write_flts_at(&a.data, a.len(), a.row_dims(), out, depth),
        Value::List(l) => {
            if depth > crate::value::max_nest() {
                return false;
            }
            out.push('[');
            for (i, el) in l.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                if out.failed() || !write_at(syms, el, display, out, depth + 1, ancestor) {
                    out.push(']');
                    return false;
                }
            }
            out.push(']');
        }
        Value::Dict(d) => {
            if depth > crate::value::max_nest() {
                return false;
            }
            let mut current = ancestor;
            while let Some(entry) = current {
                if Rc::ptr_eq(entry.dict, d) {
                    return false;
                }
                current = entry.parent;
            }
            let entry = DictAncestor { dict: d, parent: ancestor };
            out.push_str(":{");
            if let Ok(d) = d.try_borrow() {
                for i in 0..d.len() {
                    if i > 0 {
                        out.push(' ');
                    }
                    out.push('[');
                    let pair = write_at(syms, &d.keys()[i], display, out, depth + 1, Some(&entry)) && {
                        out.push(' ');
                        write_at(syms, &d.vals()[i], display, out, depth + 1, Some(&entry))
                    };
                    out.push(']');
                    if !pair {
                        out.push('}');
                        return false;
                    }
                }
            }
            out.push('}');
        }
        Value::Fn(f) => write_arity(func_arity(f), out),
        Value::Prim(p) => out.push_str(syms.name(*p)),
        Value::Ext(e) => {
            #[cfg(feature = "host")]
            if let Some(t) = e.0.host_format(display) {
                out.push_str(&t);
                return !out.failed();
            }
            out.push(':');
            out.push_str(e.0.type_name());
        }
    }
    !out.failed()
}

pub fn func_arity(f: &Func) -> u8 {
    match f {
        Func::Code { tree, node, .. } => match tree.node(*node) {
            // a projection displays by the number of arguments it still takes
            Node::Fn { arity, args, has_args, .. } => {
                let holes = if *has_args { tree.ids(*args).iter().filter(|&&q| q == crate::tree::NONE.0).count() } else { 0 };
                if holes > 0 {
                    holes as u8
                } else {
                    *arity
                }
            }
            Node::Monad { .. } => 1,
            Node::Dyad { .. } => 2,
            Node::Adv { dyad, .. } => {
                if *dyad {
                    2
                } else {
                    1
                }
            }
            _ => 0,
        },
        Func::Lazy(l) => l.arity,
        Func::Proj { args, .. } => {
            let holes = args.iter().filter(|q| matches!(q, crate::value::Slot::Hole)).count();
            (if holes > 0 { holes } else { args.len() }).min(255) as u8
        }
        Func::Native { arity, .. } => {
            if *arity == WILDCARD {
                0
            } else {
                *arity
            }
        }
    }
}

pub fn to_string(syms: &Interner, v: &Value) -> String {
    let mut s = String::new();
    write_value(syms, v, false, &mut s);
    s
}

/// `f` with exactly `prec` digits after the point, correctly rounded (C's `%.*f`).
pub fn write_fixed<S: Sink>(f: Flt, prec: usize, out: &mut S) {
    if f.is_nan() {
        out.push_str("nan");
    } else if f.is_infinite() {
        out.push_str(if f < 0.0 { "-inf" } else { "inf" });
    } else {
        let _ = write!(out, "{:.*}", prec, f);
    }
}
