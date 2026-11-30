//! Kernels for a desktop (feature `speed`): the numeric array loops written so that the compiler vectorises them, for the operand kinds
//! the generic loop of `ops::array_op` goes through one element at a time (a comparison, a mixed integer and float pair, the minimum and
//! maximum of floats), and the shorter paths of the reductions and of a few primitives. Off for boards: it is code size they have no room
//! for, and the generic loops give the same answers (the conformance suite runs both).
//!
//! The results are those of the generic loops, bit for bit: integers wrap at the build width as they do there, a float result is the
//! one IEEE operation on the two numbers (an integer operand is converted first), a comparison is 0 or 1.
use alloc::rc::Rc;
use alloc::vec::Vec;

use crate::error::Result;
use crate::ops::{dims_of, shaped_like, Atomic};
use crate::value::{try_push, try_vec, Arr, Dict, Flt, Int, Value};

/// One operand of a pairing: a flat run, or one number repeated.
enum S<'a> {
    I(&'a [Int]),
    F(&'a [Flt]),
    Ki(Int),
    Kf(Flt),
}

fn side(v: &Value) -> Option<S<'_>> {
    match v {
        Value::Ints(a) => Some(S::I(&a.data)),
        Value::Flts(a) => Some(S::F(&a.data)),
        Value::Int(i) => Some(S::Ki(*i)),
        Value::Flt(f) => Some(S::Kf(*f)),
        _ => None,
    }
}

#[inline(always)]
fn vv<A: Copy, B: Copy, R>(p: &[A], q: &[B], out: &mut Vec<R>, f: impl Fn(A, B) -> R) {
    out.extend(p.iter().zip(q.iter()).map(|(a, b)| f(*a, *b)));
}
#[inline(always)]
fn vk<A: Copy, B: Copy, R>(p: &[A], q: B, out: &mut Vec<R>, f: impl Fn(A, B) -> R) {
    out.extend(p.iter().map(|a| f(*a, q)));
}
#[inline(always)]
fn kv<A: Copy, B: Copy, R>(p: A, q: &[B], out: &mut Vec<R>, f: impl Fn(A, B) -> R) {
    out.extend(q.iter().map(|b| f(p, *b)));
}

/// `x op y` for numeric operands of the same shape (or one of them a number): `Ok(None)` when this module does not do the pair or the
/// operator, and the generic loop does.
pub(crate) fn array(op: Atomic, a: &Value, b: &Value) -> Result<Option<Value>> {
    let (x, y) = match (side(a), side(b)) {
        (Some(x), Some(y)) => (x, y),
        _ => return Ok(None),
    };
    // the shape: two arrays agree exactly (the generic loop broadcasts a lower rank), or one is a number
    let like = match (a, b) {
        (Value::Ints(_) | Value::Flts(_), Value::Ints(_) | Value::Flts(_)) => {
            let (p, q) = (dims_of(a), dims_of(b));
            if p.0 != q.0 || p.1 != q.1 || p.2 != q.2 || p.3 != q.3 {
                return Ok(None);
            }
            a
        }
        (Value::Ints(_) | Value::Flts(_), _) => a,
        (_, Value::Ints(_) | Value::Flts(_)) => b,
        _ => return Ok(None),
    };
    let n = dims_of(like).3;
    use Atomic::*;
    if !matches!(op, Add | Sub | Mul | Div | Rem | IDiv | Min | Max | Less | More | Eq) {
        return Ok(None);
    }
    // integers against integers
    let ints = matches!((&x, &y), (S::I(_) | S::Ki(_), S::I(_) | S::Ki(_)));
    if matches!(op, Rem | IDiv) && !ints {
        return Ok(None);
    }
    // (a zero divisor is the generic loop's, which makes :undefined of it)
    if ints && matches!(op, Div | Rem | IDiv) {
        let zero = match &y {
            S::I(q) => q.iter().any(|v| *v == 0),
            S::Ki(q) => *q == 0,
            _ => false,
        };
        if zero {
            return Ok(None);
        }
    }
    // (integers under `%` are divided as floats, below)
    if ints && op != Div {
        let mut out: Vec<Int> = try_vec(n)?;
        macro_rules! go {
            ($f:expr) => {
                match (&x, &y) {
                    (S::I(p), S::I(q)) => vv(p, q, &mut out, $f),
                    (S::I(p), S::Ki(q)) => vk(p, *q, &mut out, $f),
                    (S::Ki(p), S::I(q)) => kv(*p, q, &mut out, $f),
                    _ => return Ok(None),
                }
            };
        }
        match op {
            Add => go!(|a: Int, b: Int| a.wrapping_add(b)),
            Sub => go!(|a: Int, b: Int| a.wrapping_sub(b)),
            Mul => go!(|a: Int, b: Int| a.wrapping_mul(b)),
            Min => go!(|a: Int, b: Int| a.min(b)),
            Max => go!(|a: Int, b: Int| a.max(b)),
            Less => go!(|a: Int, b: Int| (a < b) as Int),
            More => go!(|a: Int, b: Int| (a > b) as Int),
            Eq => go!(|a: Int, b: Int| (a == b) as Int),
            Rem => go!(|a: Int, b: Int| a.wrapping_rem(b)),
            IDiv => go!(|a: Int, b: Int| a.wrapping_div(b)),
            _ => return Ok(None),
        }
        return Ok(Some(shaped_like(like, Some(out), None)));
    }
    // at least one float: the integer operand is converted, element by element
    macro_rules! gof {
        ($out:ty, $f:expr) => {{
            let mut out: Vec<$out> = try_vec(n)?;
            match (&x, &y) {
                (S::F(p), S::F(q)) => vv(p, q, &mut out, $f),
                (S::I(p), S::I(q)) => vv(p, q, &mut out, |a: Int, b: Int| $f(a as Flt, b as Flt)),
                (S::I(p), S::Ki(q)) => vk(p, *q, &mut out, |a: Int, b: Int| $f(a as Flt, b as Flt)),
                (S::Ki(p), S::I(q)) => kv(*p, q, &mut out, |a: Int, b: Int| $f(a as Flt, b as Flt)),
                (S::F(p), S::Kf(q)) => vk(p, *q, &mut out, $f),
                (S::F(p), S::Ki(q)) => vk(p, *q as Flt, &mut out, $f),
                (S::Kf(p), S::F(q)) => kv(*p, q, &mut out, $f),
                (S::Ki(p), S::F(q)) => kv(*p as Flt, q, &mut out, $f),
                (S::I(p), S::F(q)) => vv(p, q, &mut out, |a: Int, b: Flt| $f(a as Flt, b)),
                (S::F(p), S::I(q)) => vv(p, q, &mut out, |a: Flt, b: Int| $f(a, b as Flt)),
                (S::I(p), S::Kf(q)) => vk(p, *q, &mut out, |a: Int, b: Flt| $f(a as Flt, b)),
                (S::Kf(p), S::I(q)) => kv(*p, q, &mut out, |a: Flt, b: Int| $f(a, b as Flt)),
                _ => return Ok(None),
            }
            out
        }};
    }
    // (the generic loop's rules: Min and Max keep the first operand unless the second is strictly smaller or larger, which is
    // what a NaN needs; Div has no zero test here: a zero divisor is the generic loop's, which makes :undefined of it)
    if op == Div {
        let zero = match &y {
            S::F(q) => q.iter().any(|v| *v == 0.0),
            S::I(q) => q.iter().any(|v| *v == 0),
            S::Kf(q) => *q == 0.0,
            S::Ki(q) => *q == 0,
        };
        if zero {
            return Ok(None);
        }
    }
    let flts: Vec<Flt> = match op {
        Add => gof!(Flt, |a: Flt, b: Flt| a + b),
        Sub => gof!(Flt, |a: Flt, b: Flt| a - b),
        Mul => gof!(Flt, |a: Flt, b: Flt| a * b),
        Div => gof!(Flt, |a: Flt, b: Flt| a / b),
        Min => gof!(Flt, |a: Flt, b: Flt| if b < a { b } else { a }),
        Max => gof!(Flt, |a: Flt, b: Flt| if b > a { b } else { a }),
        _ => {
            let ints: Vec<Int> = match op {
                Less => gof!(Int, |a: Flt, b: Flt| (a < b) as Int),
                More => gof!(Int, |a: Flt, b: Flt| (a > b) as Int),
                _ => gof!(Int, |a: Flt, b: Flt| (a == b) as Int),
            };
            return Ok(Some(shaped_like(like, Some(ints), None)));
        }
    };
    Ok(Some(shaped_like(like, None, Some(flts))))
}

/// The minimum or maximum of a float vector as the generic fold gives it: the first element, replaced by a later one that is strictly
/// smaller (larger); so a NaN first stays, and a NaN later is passed over. Independent lanes, then a final reduction. A result that is a zero is the
/// first zero of the vector (the fold keeps the first it met, and nothing before it is lower or higher: the sign of a zero is the one
/// place the lanes could differ).
pub(crate) fn flt_extreme(x: &[Flt], max: bool) -> Flt {
    if x[0].is_nan() {
        return x[0];
    }
    // min/max ignore a later NaN. Independent lanes let vector hardware
    // overlap reductions, while the final zero check preserves ties.
    let extreme = |a: Flt, b: Flt| if max { a.max(b) } else { a.min(b) };
    let mut lane = [x[0]; 16];
    let mut chunks = x.chunks_exact(lane.len());
    for chunk in &mut chunks {
        for (acc, &value) in lane.iter_mut().zip(chunk) {
            *acc = extreme(*acc, value);
        }
    }
    let r = lane.into_iter().chain(chunks.remainder().iter().copied()).fold(x[0], extreme);
    if r == 0.0 {
        return x.iter().copied().find(|v| *v == 0.0).unwrap_or(r);
    }
    r
}

/// The grade of a float vector: the indices that put it in ascending order, equal elements in the order they have, NaN last (as numpy
/// sorts). Sorting (key, index) pairs, the key an unsigned integer that orders as the float does, compares two numbers and not two
/// indirections into the vector; the pair's order breaks ties by index, which makes the sort the stable one.
pub(crate) fn grade_flts(x: &[Flt]) -> Result<Vec<usize>> {
    let mut keys: Vec<(u64, usize)> = try_vec(x.len())?;
    keys.extend(x.iter().enumerate().map(|(i, &f)| {
        let k = if f.is_nan() {
            u64::MAX
        } else {
            let bits = if f == 0.0 { 0u64 } else { (f as f64).to_bits() };
            if bits >> 63 == 1 {
                !bits
            } else {
                bits | (1 << 63)
            }
        };
        (k, i)
    }));
    keys.sort_unstable();
    let mut idx: Vec<usize> = try_vec(x.len())?;
    idx.extend(keys.iter().map(|k| k.1));
    Ok(idx)
}

/// `x op y` that is made in the buffer of an operand nobody else holds (a temporary: `(a+b)*c` makes one for `a+b`), so that no new vector is
/// allocated and written: the same numbers the loops of `array` give. Integers with integers, floats with floats, a number repeated, equal
/// shapes; the operators whose result has the kind of the operands. The operands come back when this is not the case.
pub(crate) fn array_owned(op: Option<Atomic>, x: Value, y: Value) -> core::result::Result<Value, (Value, Value)> {
    use alloc::rc::Rc;
    use Atomic::*;
    let op = match op {
        Some(op @ (Add | Sub | Mul | Min | Max)) => op,
        Some(op @ (Less | More | Eq)) if matches!((&x, &y), (Value::Ints(_), Value::Ints(_) | Value::Int(_)) | (Value::Int(_), Value::Ints(_))) => op,
        _ => return Err((x, y)),
    };
    // which operand's buffer: the left one when it is an array that nobody else holds, else the right one
    let unique = |v: &Value| match v {
        Value::Ints(a) => Rc::strong_count(a) == 1 && Rc::weak_count(a) == 0,
        Value::Flts(a) => Rc::strong_count(a) == 1 && Rc::weak_count(a) == 0,
        _ => false,
    };
    let left = unique(&x);
    if !left && !unique(&y) {
        return Err((x, y));
    }
    let (arr, other) = if left { (&x, &y) } else { (&y, &x) };
    let ok = match (arr, other) {
        (Value::Ints(_), Value::Int(_)) | (Value::Flts(_), Value::Flt(_)) => true,
        (Value::Ints(p), Value::Ints(q)) => p.rank() == q.rank() && dims_of(arr) == dims_of(other),
        (Value::Flts(p), Value::Flts(q)) => p.rank() == q.rank() && dims_of(arr) == dims_of(other),
        _ => false,
    };
    if !ok {
        return Err((x, y));
    }
    let (mut a, b) = if left { (x, y) } else { (y, x) };
    // (`a` is the buffer, `b` the other operand; f(buffer element, other element), flipped when the buffer was the right operand)
    macro_rules! go {
        ($ty:ident, $sc:ident, $f:expr) => {{
            let f = $f;
            let Value::$ty(rc) = &mut a else { unreachable!() };
            let Some(arr) = Rc::get_mut(rc) else { return Err(if left { (a, b) } else { (b, a) }) };
            match &b {
                Value::$ty(o) => {
                    if left {
                        arr.data.iter_mut().zip(o.data.iter()).for_each(|(p, q)| *p = f(*p, *q));
                    } else {
                        arr.data.iter_mut().zip(o.data.iter()).for_each(|(p, q)| *p = f(*q, *p));
                    }
                }
                Value::$sc(k) => {
                    let k = *k;
                    if left {
                        arr.data.iter_mut().for_each(|p| *p = f(*p, k));
                    } else {
                        arr.data.iter_mut().for_each(|p| *p = f(k, *p));
                    }
                }
                _ => unreachable!(),
            }
        }};
    }
    match (&a, op) {
        (Value::Ints(_), Add) => go!(Ints, Int, |p: Int, q: Int| p.wrapping_add(q)),
        (Value::Ints(_), Sub) => go!(Ints, Int, |p: Int, q: Int| p.wrapping_sub(q)),
        (Value::Ints(_), Mul) => go!(Ints, Int, |p: Int, q: Int| p.wrapping_mul(q)),
        (Value::Ints(_), Min) => go!(Ints, Int, |p: Int, q: Int| p.min(q)),
        (Value::Ints(_), Max) => go!(Ints, Int, |p: Int, q: Int| p.max(q)),
        (Value::Ints(_), Less) => go!(Ints, Int, |p: Int, q: Int| (p < q) as Int),
        (Value::Ints(_), More) => go!(Ints, Int, |p: Int, q: Int| (p > q) as Int),
        (Value::Ints(_), Eq) => go!(Ints, Int, |p: Int, q: Int| (p == q) as Int),
        (Value::Flts(_), Add) => go!(Flts, Flt, |p: Flt, q: Flt| p + q),
        (Value::Flts(_), Sub) => go!(Flts, Flt, |p: Flt, q: Flt| p - q),
        (Value::Flts(_), Mul) => go!(Flts, Flt, |p: Flt, q: Flt| p * q),
        (Value::Flts(_), Min) => go!(Flts, Flt, |p: Flt, q: Flt| if q < p { q } else { p }),
        (Value::Flts(_), Max) => go!(Flts, Flt, |p: Flt, q: Flt| if q > p { q } else { p }),
        _ => return Err(if left { (a, b) } else { (b, a) }),
    }
    Ok(a)
}

/// The order-preserving key of a float for sorting runs of equal values together: `-0.0` and `0.0` are one value, and so are all the NaNs
/// (as `same_key` has them).
#[inline]
fn flt_key(f: Flt) -> u64 {
    let f = f as f64;
    if f.is_nan() {
        return u64::MAX;
    }
    let b = if f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() };
    if b >> 63 == 1 {
        !b
    } else {
        b | (1 << 63)
    }
}

/// The (key, position) pairs of a flat vector, sorted: the equal values are runs, each in order of position.
fn runs_of<K: Ord + Copy>(keys: impl Iterator<Item = K>, n: usize) -> Result<Option<Vec<(K, u32)>>> {
    if n >= u32::MAX as usize {
        return Ok(None);
    }
    let mut p: Vec<(K, u32)> = try_vec(n)?;
    p.extend(keys.enumerate().map(|(i, k)| (k, i as u32)));
    p.sort_unstable();
    Ok(Some(p))
}

/// Use direct indexing when the integer span is small compared to the input.
/// Eight elements per possible key bounds the extra storage even for groups
/// (one Vec header per slot). Sparse keys keep the sort-based implementation.
fn dense_int_range(data: &[Int]) -> Option<(Int, usize)> {
    let &first = data.first()?;
    let (min, max) = data.iter().fold((first, first), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    let span = usize::try_from(max.abs_diff(min)).ok()?.checked_add(1)?;
    (span <= data.len() / 8).then_some((min, span))
}

/// The row positions for already ordered integers, or a stable counting sort for a small key range.
pub(crate) fn grade_ints(data: &[Int], down: bool) -> Result<Option<Value>> {
    let n = data.len();
    if n < 64 {
        return Ok(None);
    }
    if data.is_sorted() {
        let mut indices = try_vec(n)?;
        if down {
            indices.extend((0..n).rev().map(|i| i as Int));
        } else {
            indices.extend((0..n).map(|i| i as Int));
        }
        return Ok(Some(Value::ints(indices)));
    }
    // These two keys can rule out a small range before scanning for the extrema.
    if data[0].abs_diff(data[n - 1]) as u128 >= (n / 8) as u128 {
        return Ok(None);
    }
    let Some((min, span)) = dense_int_range(data) else { return Ok(None) };
    let mut offsets = try_vec(span)?;
    offsets.resize(span, 0usize);
    for &key in data {
        offsets[key.abs_diff(min) as usize] += 1;
    }
    let mut start = 0;
    for slot in &mut offsets {
        let count = *slot;
        *slot = start;
        start += count;
    }
    let mut indices = try_vec(n)?;
    indices.resize(n, 0);
    for (index, &key) in data.iter().enumerate() {
        let position = &mut offsets[key.abs_diff(min) as usize];
        indices[*position] = index as Int;
        *position += 1;
    }
    if down {
        indices.reverse();
    }
    Ok(Some(Value::ints(indices)))
}

/// For strings and symbols, dictionary equality agrees with grouping equality.
/// Short lists use the generic loop. Other kinds (including chars alongside
/// strings) can have different equality rules, so they also use that loop.
fn label_keys(a: &Value) -> Option<&[Value]> {
    let Value::List(keys) = a else { return None };
    (keys.len() >= 32 && keys.iter().all(|k| matches!(k, Value::Str(_) | Value::Sym(_)))).then_some(keys)
}

#[inline]
fn label_slot(index: &Dict, key: &Value) -> Option<usize> {
    // Hashing each label costs more than a short scan when very few recur.
    if index.len() <= 4 {
        return index.keys().iter().position(|other| crate::value::key_eq(other, key));
    }
    index.find(key)
}

/// `?x` in order of first occurrence.
pub(crate) fn unique(a: &Value) -> Result<Option<Value>> {
    macro_rules! go {
        ($x:expr, $key:expr, $mk:path) => {{
            let n = $x.data.len();
            if n < 2 {
                return Ok(None);
            }
            let Some(p) = runs_of($x.data.iter().map($key), n)? else { return Ok(None) };
            let mut first: Vec<u32> = try_vec(n)?;
            first.extend(p.iter().enumerate().filter(|(k, q)| *k == 0 || p[*k - 1].0 != q.0).map(|(_, q)| q.1));
            first.sort_unstable();
            let mut out = try_vec(first.len())?;
            out.extend(first.iter().map(|&i| $x.data[i as usize]));
            Ok(Some($mk(out)))
        }};
    }
    match a {
        Value::Ints(x) if x.rank() == 1 => {
            if let Some((min, span)) = dense_int_range(&x.data) {
                let mut seen = try_vec(span)?;
                seen.resize(span, false);
                let mut out = try_vec(span)?;
                for &key in x.data.iter() {
                    let present = &mut seen[key.abs_diff(min) as usize];
                    if !*present {
                        *present = true;
                        out.push(key);
                    }
                }
                return Ok(Some(Value::ints(out)));
            }
            go!(x, |&v| v, Value::ints)
        }
        Value::Flts(x) if x.rank() == 1 => go!(x, |&v| flt_key(v), Value::flts),
        _ => {
            let Some(keys) = label_keys(a) else { return Ok(None) };
            let mut index = Dict::default();
            for key in keys {
                if label_slot(&index, key).is_none() {
                    index.set(key.clone(), Value::Undefined)?;
                }
            }
            let mut out = try_vec(index.len())?;
            out.extend_from_slice(index.keys());
            Value::raw_list(out).map(Some)
        }
    }
}

#[inline]
fn account_dense_run(count: &mut usize, order: &mut Vec<usize>, slot: usize, len: usize) -> bool {
    let first = *count == 0;
    if first {
        order.push(slot);
    }
    *count += len;
    first
}

#[inline]
fn write_dense_position(indices: &mut [Int], next: &mut usize, position: usize) {
    indices[*next] = position as Int;
    *next += 1;
}

#[inline]
fn dense_integer_slot(key: Int, min: Int) -> usize {
    key.abs_diff(min) as usize
}

/// Build groups in first-seen order from validated slots in 0..span.
fn dense_groups<T>(keys: &[T], span: usize, slot_of: impl Fn(&T) -> usize) -> Result<Value> {
    let n = keys.len();
    let mut counts = try_vec(span)?;
    counts.resize(span, 0usize);
    let mut order = try_vec(span)?;
    let mut clustered = true;
    for run in keys.chunk_by(|a, b| slot_of(a) == slot_of(b)) {
        let slot = slot_of(&run[0]);
        clustered &= account_dense_run(&mut counts[slot], &mut order, slot, run.len());
    }

    let width = counts[order[0]];
    if order.iter().all(|&slot| counts[slot] == width) {
        // Construct the rectangular result in its final storage. Clustered keys
        // already have the requested row order, including descending key runs.
        let mut indices = try_vec(n)?;
        if clustered {
            indices.extend((0..n).map(|i| i as Int));
        } else {
            indices.resize(n, 0);
            for (row, &slot) in order.iter().enumerate() {
                counts[slot] = row * width;
            }
            for (i, key) in keys.iter().enumerate() {
                let next = &mut counts[slot_of(key)];
                write_dense_position(&mut indices, next, i);
            }
        }
        let shape = [order.len() as u32, width as u32];
        return Ok(Value::Ints(Rc::new(Arr::shaped(indices, &shape))));
    }

    // Ragged groups keep their individual vectors. Each capacity is now exact.
    let mut groups = try_vec(span)?;
    for count in counts {
        groups.push(try_vec(count)?);
    }
    let mut start = 0;
    for run in keys.chunk_by(|a, b| slot_of(a) == slot_of(b)) {
        let end = start + run.len();
        let positions = &mut groups[slot_of(&run[0])];
        if run.len() == 1 {
            positions.push(start as Int);
        } else {
            positions.extend((start..end).map(|i| i as Int));
        }
        start = end;
    }
    let mut out = try_vec(order.len())?;
    for slot in order {
        out.push(Value::ints(core::mem::take(&mut groups[slot])));
    }
    Value::raw_list(out)
}

/// `=x`: the positions of each value, the values in order of first occurrence.
pub(crate) fn group(a: &Value) -> Result<Option<Value>> {
    if let Some(keys) = label_keys(a) {
        // Interned symbols already carry integer identities. Use a direct table when
        // the live IDs occupy a small span; sparse IDs and mixed labels keep the dictionary.
        if let Some(Value::Sym(first)) = keys.first() {
            let bounds = keys.iter().try_fold((first.0, first.0), |(lo, hi), key| match key {
                Value::Sym(id) => Some((lo.min(id.0), hi.max(id.0))),
                _ => None,
            });
            if let Some((lo, hi)) = bounds {
                let span = u64::from(hi - lo) + 1;
                if keys.len() < u32::MAX as usize && span <= (keys.len() / 8) as u64 {
                    return dense_groups(keys, span as usize, |key| match key {
                        Value::Sym(id) => (id.0 - lo) as usize,
                        _ => unreachable!("validated symbol column"),
                    }).map(Some);
                }
            }
        }
        let mut index = Dict::default();
        let mut groups: Vec<Vec<Int>> = Vec::new();
        for (position, key) in keys.iter().enumerate() {
            let slot = match label_slot(&index, key) {
                Some(slot) => slot,
                None => {
                    let slot = index.len();
                    index.set(key.clone(), Value::Undefined)?;
                    try_push(&mut groups, Vec::new())?;
                    slot
                }
            };
            try_push(&mut groups[slot], position as Int)?;
        }
        let mut out = try_vec(groups.len())?;
        out.extend(groups.into_iter().map(Value::ints));
        return Value::from_items(out).map(Some);
    }

    let Value::Ints(x) = a else { return Ok(None) };
    let n = x.data.len();
    if x.rank() != 1 || n < 2 {
        return Ok(None);
    }
    if n < u32::MAX as usize {
        if let Some((min, span)) = dense_int_range(&x.data) {
            return dense_groups(&x.data, span, |&key| dense_integer_slot(key, min)).map(Some);
        }
    }
    let Some(p) = runs_of(x.data.iter().copied(), n)? else { return Ok(None) };
    // (first position, start, end) of each run, in order of first position
    let mut runs: Vec<(u32, u32, u32)> = Vec::new();
    let mut s = 0;
    while s < n {
        let mut e = s + 1;
        while e < n && p[e].0 == p[s].0 {
            e += 1;
        }
        crate::value::try_push(&mut runs, (p[s].1, s as u32, e as u32))?;
        s = e;
    }
    runs.sort_unstable();
    let mut out = try_vec(runs.len())?;
    for &(_, s, e) in &runs {
        let mut g: Vec<Int> = try_vec((e - s) as usize)?;
        g.extend(p[s as usize..e as usize].iter().map(|q| q.1 as Int));
        out.push(Value::ints(g));
    }
    Value::from_items(out).map(Some)
}

/// `a@b` for a flat vector `a` of integers or floats and a flat vector `b` of integers that are all in range (counting back from the end
/// when negative): the elements picked, without making each one a value. Any other case, an index out of range included, is the generic
/// loop's.
pub(crate) fn gather(a: &Value, b: &Value) -> Result<Option<Value>> {
    let Value::Ints(ix) = b else { return Ok(None) };
    if ix.rank() != 1 || ix.data.is_empty() {
        return Ok(None);
    }
    fn pick<T: Copy>(x: &[T], ix: &[Int]) -> Result<Option<Vec<T>>> {
        // A clustered group selects one contiguous range. Check every interior
        // index before copying the slice; equal endpoints alone permit repeats.
        if let Ok(start) = usize::try_from(ix[0]) {
            if let Some(slice) = x.get(start..).and_then(|tail| tail.get(..ix.len())) {
                if usize::try_from(ix[ix.len() - 1]).ok() == Some(start + ix.len() - 1)
                    && ix.iter().enumerate().all(|(offset, &i)| i == (start + offset) as Int)
                {
                    let mut out = try_vec(slice.len())?;
                    out.extend_from_slice(slice);
                    return Ok(Some(out));
                }
            }
        }
        // Group positions are nonnegative. One unsigned comparison checks
        // both bounds and leaves a straight gather in the common case.
        if ix.iter().all(|&i| (i as u64) < x.len() as u64) {
            let mut out = try_vec(ix.len())?;
            out.extend(ix.iter().map(|&i| x[i as usize]));
            return Ok(Some(out));
        }
        let n = x.len() as i128;
        if n == 0 || ix.iter().any(|&i| (i as i128) < -n || (i as i128) >= n) {
            return Ok(None);
        }
        let mut out: Vec<T> = try_vec(ix.len())?;
        out.extend(ix.iter().map(|&i| x[if i < 0 { (i as i128 + n) as usize } else { i as usize }]));
        Ok(Some(out))
    }
    Ok(match a {
        Value::Ints(x) if x.rank() == 1 => pick(&x.data, &ix.data)?.map(Value::ints),
        Value::Flts(x) if x.rank() == 1 => pick(&x.data, &ix.data)?.map(Value::flts),
        _ => None,
    })
}

/// `k#b` for a flat vector `b` of integers or floats when `k` asks for more elements than there are: the vector repeated, from its start
/// (`k` positive) or ending at its end (`k` negative).
pub(crate) fn take_cycle(k: Int, b: &Value) -> Result<Option<Value>> {
    fn rep<T: Copy>(x: &[T], k: Int) -> Result<Option<Vec<T>>> {
        let n = x.len();
        let count = k.unsigned_abs() as usize;
        if n == 0 || count <= n {
            return Ok(None);
        }
        let start = if k >= 0 { 0 } else { n - count % n };
        let mut out: Vec<T> = try_vec(count)?;
        let mut j = start % n;
        for _ in 0..count {
            out.push(x[j]);
            j += 1;
            if j == n {
                j = 0;
            }
        }
        Ok(Some(out))
    }
    Ok(match b {
        Value::Ints(x) if x.rank() == 1 => rep(&x.data, k)?.map(Value::ints),
        Value::Flts(x) if x.rank() == 1 => rep(&x.data, k)?.map(Value::flts),
        _ => None,
    })
}

#[cfg(test)]
mod group_tests {
    use super::*;
    use crate::sym::SymId;

    fn assert_groups(input: Value, keys: &[usize]) {
        let groups = group(&input).expect("grouping small input").expect("optimized grouping");
        let mut seen = Vec::new();
        for &key in keys {
            if !seen.contains(&key) {
                seen.push(key);
            }
        }
        assert_eq!(groups.len(), Some(seen.len()));
        for (i, key) in seen.into_iter().enumerate() {
            let row = groups.item(i);
            let expected = keys.iter().enumerate().filter_map(|(j, &k)| (k == key).then_some(j as Int));
            let mut count = 0;
            for j in expected {
                assert_eq!(row.item(count).as_int(), Some(j));
                count += 1;
            }
            assert_eq!(row.len(), Some(count));
        }
    }

    #[test]
    fn group_all_short_three_key_histories() {
        for len in 1..=6 {
            for mut code in 0..3usize.pow(len) {
                let mut keys = Vec::new();
                for _ in 0..len {
                    // Each expanded stream qualifies for the packed and label paths.
                    keys.extend(core::iter::repeat_n(code % 3, 32));
                    code /= 3;
                }
                for spacing in [1, 1024] {
                    let ints = keys.iter().map(|&k| (k * spacing) as Int).collect();
                    let symbols = keys.iter().map(|&k| Value::Sym(SymId((k * spacing + 4) as u32))).collect();
                    assert_groups(Value::ints(ints), &keys);
                    assert_groups(Value::raw_list(symbols).expect("symbol list"), &keys);
                }
            }
        }
    }
}

#[cfg(kani)]
mod gather_proofs {
    use super::*;
    use core::mem::ManuallyDrop;

    #[kani::proof]
    fn packed_float_gather_preserves_selected_bits() {
        let prices = [(); 4].map(|_| Flt::from_bits(kani::any()));
        let indices: [Int; 3] = kani::any();
        let source = ManuallyDrop::new(Value::flts(prices.to_vec()));
        let requested = ManuallyDrop::new(Value::ints(indices.to_vec()));
        let result = ManuallyDrop::new(gather(&source, &requested));
        if indices.iter().any(|i| !(-4..4).contains(i)) {
            assert!(matches!(&*result, Ok(None)));
        } else {
            let Ok(Some(Value::Flts(selected))) = &*result else {
                panic!("valid float gather must return a packed float vector")
            };
            assert_eq!(selected.rank(), 1);
            assert_eq!(selected.data.len(), indices.len());
            for (field, index) in indices.iter().enumerate() {
                let original = index.rem_euclid(4) as usize;
                assert_eq!(selected.data[field].to_bits(), prices[original].to_bits());
            }
        }
    }
}

#[cfg(kani)]
mod range_proofs {
    use super::*;

    #[kani::proof]
    fn dense_integer_slot_exact_in_valid_span() {
        let (min, key, max): (Int, Int, Int) = kani::any();
        kani::assume(min <= key && key <= max);
        let span = i128::from(max) - i128::from(min) + 1;
        kani::assume(span <= usize::MAX as i128);
        let slot = dense_integer_slot(key, min) as i128;
        assert_eq!(slot, i128::from(key) - i128::from(min));
        assert!(slot < span);
    }

    #[kani::proof]
    fn dense_run_update_keeps_first_seen_order() {
        let (before, len, slot, earlier): (usize, usize, usize, [usize; 2]) = kani::any();
        kani::assume(len > 0 && len <= usize::MAX - before);
        let mut count = before;
        let mut order = Vec::with_capacity(3);
        order.extend_from_slice(&earlier);
        let first = account_dense_run(&mut count, &mut order, slot, len);
        assert_eq!(count, before + len);
        assert_eq!(first, before == 0);
        assert_eq!(order.len(), earlier.len() + usize::from(first));
        let i = usize::from(kani::any::<bool>());
        assert_eq!(order[i], earlier[i]);
        if first {
            assert_eq!(order[earlier.len()], slot);
        }
        core::mem::forget(order);
    }

    #[kani::proof]
    fn dense_row_update_writes_only_the_reserved_slot() {
        let before: [Int; 3] = kani::any();
        let (slot, position): (usize, Int) = kani::any();
        kani::assume(slot < before.len() && position >= 0);
        let mut indices = before;
        let mut next = slot;
        write_dense_position(&mut indices, &mut next, position as usize);
        assert_eq!(next, slot + 1);
        let i = usize::from(kani::any::<u8>() % 3);
        assert_eq!(indices[i], if i == slot { position } else { before[i] });
    }

    #[kani::proof]
    fn dense_integer_span_three_keys() {
        let (a, b, c): (Int, Int, Int) = kani::any();
        let mut keys = [a; 24];
        keys[1] = b;
        keys[23] = c;
        let lo = i128::from(a).min(i128::from(b)).min(i128::from(c));
        let hi = i128::from(a).max(i128::from(b)).max(i128::from(c));
        let span = hi - lo + 1;
        match dense_int_range(&keys) {
            Some((min, slots)) => {
                assert_eq!(lo, i128::from(min));
                assert!(span <= 3 && slots as i128 == span);
                for key in [a, b, c] {
                    assert!((key.abs_diff(min) as usize) < slots);
                }
            }
            None => assert!(span > 3),
        }
    }
}
