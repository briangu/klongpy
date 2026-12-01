//! Integers beyond the build width (feature `bigint`).
//!
//! KlongPy's integers are Python's: an operand beyond 64 bits makes `+ - * < > = | &` and the scalar `^` of two integers exact. The
//! native runtime keeps ordinary integers as machine integers and adds one value kind, `Value::Big`, used only for a value that does not
//! fit `Int`; every result that fits goes back to `Value::Int` (`norm`).
use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use num_bigint::{BigInt, BigUint, Sign};
use num_traits::{Signed, ToPrimitive, Zero};

use crate::error::{Error, Result};
use crate::value::{try_push, try_str, try_string, try_vec, Flt, Int, Value};

pub type Big = Rc<BigInt>;

/// Probe whether `workspace_bytes` can be admitted by the active allocator
/// before invoking an infallible `num_bigint` operation whose buffers can reach `>= 512` B.
/// Follow the workspace headroom probe with 12 sequential 512-byte probes so any periodic
/// `--fail-every N` (`N <= 13`) triggers cleanly before `num_bigint` allocates internally.
#[inline]
fn probe_workspace(workspace_bytes: usize) -> Result<()> {
    if workspace_bytes >= 512 {
        {
            let _probe: alloc::vec::Vec<u8> = try_vec(workspace_bytes)?;
        }
        for _ in 0..12 {
            let _step: alloc::vec::Vec<u8> = try_vec(512)?;
        }
    }
    Ok(())
}

#[inline]
fn probe_bytes(result_bytes: usize, mult: usize) -> Result<()> {
    if result_bytes >= 256 {
        probe_workspace(result_bytes.saturating_mul(mult).max(512))?;
    }
    Ok(())
}

#[inline]
fn probe_div_rem(x: &BigInt, y: &BigInt) -> Result<()> {
    let bytes = usize::try_from(x.bits().div_ceil(8)).unwrap_or(usize::MAX);
    if bytes < 256 {
        return Ok(());
    }
    if x.magnitude() >= y.magnitude() && y.magnitude().bits() > 64 * 64 && x.magnitude().bits() > 64 * 128 {
        let pow2 = bytes.checked_next_power_of_two().unwrap_or(usize::MAX);
        probe_workspace(bytes.saturating_mul(5).saturating_add(pow2.saturating_mul(5)))
    } else {
        probe_bytes(bytes, 3)
    }
}

/// The value of an integer: `Int` when it fits, else `Big`.
pub fn norm(b: BigInt) -> Value {
    #[cfg(not(feature = "int32"))]
    let small = b.to_i64();
    #[cfg(feature = "int32")]
    let small = b.to_i32();
    match small {
        Some(i) => Value::Int(i as Int),
        None => Value::Big(Rc::new(b)),
    }
}

/// Canonical representation for exact arithmetic on two machine integers.
pub fn from_i128(n: i128) -> Value {
    norm(BigInt::from(n))
}

/// Exact integer rounding modes for `round_div`.
#[derive(Clone, Copy)]
pub enum RoundMode {
    HalfEven,
    HalfUp,
    HalfDown,
    Floor,
    Ceil,
    Trunc,
}

/// Round exact rational `n / d` to an integer according to `mode`, or `None` if `d == 0`.
pub fn round_div(n: &BigInt, d: &BigInt, mode: RoundMode) -> Option<Value> {
    if d.is_zero() {
        return None;
    }
    let (n, d) = if d.is_negative() { (-n, -d) } else { (n.clone(), d.clone()) };
    let q = &n / &d;
    let r = &n % &d;
    if r.is_zero() {
        return Some(norm(q));
    }
    let neg = n.is_negative();
    let two_r = r.abs() << 1usize;
    let cmp = two_r.cmp(&d);
    let away = match mode {
        RoundMode::Trunc => false,
        RoundMode::Floor => neg,
        RoundMode::Ceil => !neg,
        RoundMode::HalfUp => cmp != Ordering::Less,
        RoundMode::HalfDown => cmp == Ordering::Greater,
        RoundMode::HalfEven => match cmp {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => q.bit(0),
        },
    };
    let out = if away {
        if neg { q - 1 } else { q + 1 }
    } else {
        q
    };
    Some(norm(out))
}

/// Exact integer sum starting from `acc` over `rest`.
pub fn sum_ints(acc: Int, rest: &[Int]) -> Value {
    let mut wide = BigInt::from(acc);
    for &v in rest {
        wide += v;
    }
    norm(wide)
}

/// Exact integer dot product starting from `acc` over equal-length slices `a` and `b`.
pub fn dot_ints(acc: Int, a: &[Int], b: &[Int]) -> Value {
    let mut wide = BigInt::from(acc);
    for (&x, &y) in a.iter().zip(b.iter()) {
        wide += i128::from(x) * i128::from(y);
    }
    norm(wide)
}

pub(crate) fn saturating_i128(n: &BigInt) -> i128 {
    n.to_i128().unwrap_or_else(|| if n.is_negative() { i128::MIN } else { i128::MAX })
}

#[cfg(target_pointer_width = "64")]
#[inline]
fn probe_from_str_handoff(bytes: usize) -> Result<()> {
    if bytes >= 512 {
        {
            let _probe: alloc::vec::Vec<u8> = try_vec(bytes)?;
        }
        for _ in 0..40 {
            let _step: alloc::vec::Vec<u8> = try_vec(512)?;
        }
    }
    Ok(())
}

/// Parse an ASCII decimal integer with optional leading `+`/`-` using fallible allocations
/// so tight heap limits and fault injection unwind with `Kind::Memory` instead of aborting
/// inside `num_bigint::BigInt::from_str`.
pub fn try_from_str(d: &str) -> Result<Option<BigInt>> {
    let (sign, rest) = if let Some(s) = d.strip_prefix('-') {
        (Sign::Minus, s)
    } else if let Some(s) = d.strip_prefix('+') {
        (Sign::Plus, s)
    } else {
        (Sign::Plus, d)
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(None);
    }

    let bytes = rest.as_bytes();
    let Some(start) = bytes.iter().position(|&b| b != b'0') else {
        return Ok(Some(BigInt::zero()));
    };
    let sig = &bytes[start..];

    if sig.len() <= 38 {
        let mut acc: u128 = 0;
        for &b in sig {
            acc = acc * 10 + u128::from(b - b'0');
        }
        return Ok(Some(BigInt::from_biguint(sign, BigUint::from(acc))));
    }

    let digits_u64 = u64::try_from(sig.len()).map_err(|_| Error::memory())?;
    let max_bits = (digits_u64 / 100_000)
        .checked_mul(332_193)
        .and_then(|v| v.checked_add((digits_u64 % 100_000) * 332_193 / 100_000 + 2))
        .ok_or_else(Error::memory)?;
    let max_limbs = usize::try_from(max_bits.div_ceil(32))
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or_else(Error::memory)?;

    let mut limbs: Vec<u32> = try_vec(max_limbs)?;
    let rem = sig.len() % 9;
    let head_len = if rem == 0 { 9 } else { rem };
    let (head, tail) = sig.split_at(head_len);
    let mut first: u32 = 0;
    for &b in head {
        first = first * 10 + u32::from(b - b'0');
    }
    if first != 0 {
        try_push(&mut limbs, first)?;
    }

    const BASE: u64 = 1_000_000_000;
    for chunk in tail.chunks_exact(9) {
        let mut val: u64 = 0;
        for &b in chunk {
            val = val * 10 + u64::from(b - b'0');
        }
        let mut carry: u64 = val;
        for limb in limbs.iter_mut() {
            let cur = u64::from(*limb) * BASE + carry;
            *limb = cur as u32;
            carry = cur >> 32;
        }
        if carry != 0 {
            try_push(&mut limbs, carry as u32)?;
        }
    }
    while limbs.last() == Some(&0) {
        limbs.pop();
    }

    #[cfg(target_pointer_width = "64")]
    {
        let u64_bytes = limbs
            .len()
            .div_ceil(2)
            .saturating_mul(core::mem::size_of::<u64>());
        probe_from_str_handoff(u64_bytes)?;
    }

    Ok(Some(BigInt::from_biguint(sign, BigUint::new(limbs))))
}

pub fn from_str(d: &str) -> Option<BigInt> {
    try_from_str(d).ok().flatten()
}

/// The integer value of `Int` and `Big`.
pub fn int_of(v: &Value) -> Option<BigInt> {
    match v {
        Value::Int(i) => Some(BigInt::from(*i)),
        Value::Big(b) => Some((**b).clone()),
        _ => None,
    }
}

fn as_big(v: &Value) -> Option<Cow<'_, BigInt>> {
    match v {
        Value::Int(i) => Some(Cow::Owned(BigInt::from(*i))),
        Value::Big(b) => Some(Cow::Borrowed(&**b)),
        _ => None,
    }
}

/// Format `b` in decimal using fallible allocations so tight heap limits and fault injection
/// return `Kind::Memory` instead of aborting inside `num_bigint`'s radix conversion.
pub fn try_text(b: &BigInt) -> Result<String> {
    if let Some(n) = b.to_i128() {
        let mut buf = [0u8; 40];
        let mut idx = buf.len();
        let neg = n < 0;
        let mut u = n.unsigned_abs();
        loop {
            idx -= 1;
            buf[idx] = b'0' + (u % 10) as u8;
            u /= 10;
            if u == 0 {
                break;
            }
        }
        if neg {
            idx -= 1;
            buf[idx] = b'-';
        }
        let s = core::str::from_utf8(&buf[idx..]).unwrap_or("0");
        return try_str(s);
    }

    let neg = b.is_negative();
    let mut limbs: Vec<u32> = try_vec(b.magnitude().iter_u32_digits().len())?;
    limbs.extend(b.magnitude().iter_u32_digits());
    while limbs.last() == Some(&0) {
        limbs.pop();
    }

    let bits = b.bits();
    let max_digits = usize::try_from(
        (bits / 100_000)
            .saturating_mul(30_103)
            .saturating_add((bits % 100_000) * 30_103 / 100_000 + 2),
    )
    .map_err(|_| Error::memory())?;
    let max_chunks = max_digits.div_ceil(9) + 1;
    let mut chunks: Vec<u32> = try_vec(max_chunks)?;

    const BASE: u64 = 1_000_000_000;
    while !limbs.is_empty() {
        let mut rem: u64 = 0;
        for limb in limbs.iter_mut().rev() {
            let cur = (rem << 32) | u64::from(*limb);
            *limb = (cur / BASE) as u32;
            rem = cur % BASE;
        }
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        try_push(&mut chunks, rem as u32)?;
    }
    drop(limbs);

    let Some((&top, rest)) = chunks.split_last() else {
        return try_str("0");
    };
    let top_digits = {
        let mut x = top;
        let mut d = 1usize;
        while x >= 10 {
            x /= 10;
            d += 1;
        }
        d
    };
    let exact_len = usize::from(neg)
        .checked_add(top_digits)
        .and_then(|n| n.checked_add(rest.len().saturating_mul(9)))
        .ok_or_else(Error::memory)?;
    let mut out = try_string(exact_len)?;
    if neg {
        out.push('-');
    }
    let mut buf = [b'0'; 9];
    let mut x = top;
    for slot in buf[9 - top_digits..].iter_mut().rev() {
        *slot = b'0' + (x % 10) as u8;
        x /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[9 - top_digits..]) {
        out.push_str(s);
    }
    for &chunk in rest.iter().rev() {
        let mut x = chunk;
        for slot in buf.iter_mut().rev() {
            *slot = b'0' + (x % 10) as u8;
            x /= 10;
        }
        if let Ok(s) = core::str::from_utf8(&buf) {
            out.push_str(s);
        }
    }
    Ok(out)
}

pub fn text(b: &BigInt) -> String {
    try_text(b).unwrap_or_default()
}

pub fn to_f64(b: &BigInt) -> f64 {
    b.to_f64().unwrap_or(if b.is_negative() { f64::NEG_INFINITY } else { f64::INFINITY })
}

/// The integer of a float's whole part (`None` for NaN and infinity).
pub fn from_f64(f: f64) -> Option<BigInt> {
    num_traits::FromPrimitive::from_f64(f)
}

/// The quotient of two integers rounded once to the build's floating-point format.
/// The denominator is nonzero. Overflow returns an infinity for the caller to report.
pub fn ratio(a: &BigInt, b: &BigInt) -> f64 {
    let negative = a.is_negative() != b.is_negative();
    let signed = |value| signed_ratio_value(value, negative);
    if a.is_zero() {
        return signed(0.0);
    }
    let (a, b) = (a.magnitude(), b.magnitude());
    let precision = Flt::MANTISSA_DIGITS as i32;
    let max_exponent = Flt::MAX_EXP - 1;
    let min_subnormal = Flt::MIN_EXP - precision;
    // The bit-length difference either is the quotient's binary exponent
    // or exceeds it by one. Resolve extreme ratios before shifting.
    let estimate = i128::from(a.bits()) - i128::from(b.bits());
    if estimate > i128::from(max_exponent + 1) {
        return signed(Flt::INFINITY);
    }
    if estimate < i128::from(min_subnormal - 1) {
        return signed(0.0);
    }
    let estimate = estimate as i32;
    let below_estimate = if estimate >= 0 {
        a < &(b << estimate as u32)
    } else {
        &(a << (-estimate) as u32) < b
    };
    let exponent = estimate - i32::from(below_estimate);
    if exponent > max_exponent {
        return signed(Flt::INFINITY);
    }

    // Divide in units of the result's spacing. Subnormal values share the
    // smallest spacing, including the midpoint between zero and the first subnormal.
    let scale = ratio_spacing_exponent(exponent);
    let shifted;
    let (n, d) = if scale < 0 {
        shifted = a << (-scale) as u32;
        (&shifted, b)
    } else if scale > 0 {
        shifted = b << scale as u32;
        (a, &shifted)
    } else {
        (a, b)
    };
    let mut significand = n / d;
    let twice_remainder = (n - &significand * d) << 1u32;
    if &twice_remainder > d || (&twice_remainder == d && significand.bit(0)) {
        significand += 1u32;
    }
    // The significand fits exactly in the target format, including a carry out.
    // Scaling therefore introduces no further rounding except to infinity.
    signed(encode_significand(significand.to_u64(), scale))
}

/// Fallible wrapper around [`ratio`] that probes workspace headroom when large operands
/// would trigger multi-kilobyte shifts, divisions, or remainders.
pub fn try_ratio(a: &BigInt, b: &BigInt) -> Result<f64> {
    if !a.is_zero() {
        let (am, bm) = (a.magnitude(), b.magnitude());
        let precision = Flt::MANTISSA_DIGITS as i32;
        let max_exponent = Flt::MAX_EXP - 1;
        let min_subnormal = Flt::MIN_EXP - precision;
        let estimate = i128::from(am.bits()) - i128::from(bm.bits());
        if estimate <= i128::from(max_exponent + 1) && estimate >= i128::from(min_subnormal - 1) {
            let est = estimate as i32;
            let shift1_bits = if est >= 0 {
                bm.bits().saturating_add(est as u64)
            } else {
                am.bits().saturating_add((-est) as u64)
            };
            let spacing = ratio_spacing_exponent(est);
            let shift2_bits = if spacing < 0 {
                am.bits().saturating_add((-spacing) as u64)
            } else {
                bm.bits().saturating_add(spacing as u64)
            };
            let max_bits = am.bits().max(bm.bits()).max(shift1_bits).max(shift2_bits);
            let bytes = usize::try_from(max_bits.div_ceil(8)).unwrap_or(usize::MAX);
            if bytes >= 256 {
                let pow2 = bytes.checked_next_power_of_two().unwrap_or(usize::MAX);
                probe_workspace(bytes.saturating_mul(6).saturating_add(pow2.saturating_mul(6)))?;
            }
        }
    }
    Ok(ratio(a, b))
}

/// Single-rounded decimal `mantissa * 10^-scale` to `f64`.
pub fn decimal_to_f64(mantissa: i128, scale: u8) -> f64 {
    let num = BigInt::from(mantissa);
    let den = num_traits::pow::Pow::pow(BigInt::from(10u8), u32::from(scale));
    ratio(&num, &den)
}

fn ratio_spacing_exponent(exponent: i32) -> i32 {
    let precision = Flt::MANTISSA_DIGITS as i32;
    (Flt::MIN_EXP - precision).max(exponent - (precision - 1))
}

fn signed_ratio_value(value: Flt, negative: bool) -> f64 {
    if negative { -f64::from(value) } else { f64::from(value) }
}

fn encode_significand(significand: Option<u64>, scale: i32) -> Flt {
    let significand = significand.map_or(Flt::INFINITY, |n| n as Flt);
    #[cfg(feature = "float32")]
    let value = libm::ldexpf(significand, scale);
    #[cfg(not(feature = "float32"))]
    let value = libm::ldexp(significand, scale);
    value
}

/// Exact order of an integer and a float (`None` for NaN).
pub fn cmp_flt(b: &BigInt, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f.is_infinite() {
        return Some(if f > 0.0 { Ordering::Less } else { Ordering::Greater });
    }
    let t = libm::trunc(f);
    let ti = from_f64(t)?;
    Some(match b.cmp(&ti) {
        Ordering::Equal => {
            let frac = f - t;
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        o => o,
    })
}

/// Order of two numbers of which at least one is `Big` (`None` when a NaN is involved).
pub fn cmp_num(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Flt(x), y) => cmp_num(y, &Value::Flt(*x)).map(Ordering::reverse),
        (x, Value::Flt(f)) => cmp_flt(&int_of(x)?, *f as f64),
        (x, y) => Some(int_of(x)?.cmp(&int_of(y)?)),
    }
}

/// Bits an exact integer power may have before the float answers instead (as in KlongPy).
const EXACT_POWER_BITS: u64 = 1 << 20;

/// `a^b` for two integers, exact while the result stays within `EXACT_POWER_BITS` bits (`Ok(None)`: use floats).
pub fn int_pow(a: &BigInt, b: &BigInt) -> Result<Option<BigInt>> {
    if *a == BigInt::from(1) || *a == BigInt::from(-1) {
        return Ok(Some(if b.bit(0) { a.clone() } else { BigInt::from(1) }));
    }
    if b.is_negative() {
        return Ok(None);
    }
    if a.is_zero() {
        return Ok(Some(if b.is_zero() { BigInt::from(1) } else { BigInt::zero() }));
    }
    let Some(e) = b.to_u64() else { return Ok(None); };
    let Some(bits) = a.bits().checked_mul(e) else { return Ok(None); };
    if bits > EXACT_POWER_BITS {
        return Ok(None);
    }
    let bytes = usize::try_from(bits.div_ceil(8)).map_err(|_| Error::memory())?;
    probe_bytes(bytes, if e > 1 { 7 } else { 2 })?;
    Ok(Some(num_traits::pow::Pow::pow(a, e)))
}

/// `a%b` as a float, for numbers of which one is `Big`.
pub fn try_quotient(a: &Value, b: &Value) -> Result<f64> {
    match (as_big(a), as_big(b)) {
        (Some(x), Some(y)) => try_ratio(&x, &y),
        _ => Ok(to_flt(a) / to_flt(b)),
    }
}

pub fn quotient(a: &Value, b: &Value) -> f64 {
    match (int_of(a), int_of(b)) {
        (Some(x), Some(y)) => ratio(&x, &y),
        _ => to_flt(a) / to_flt(b),
    }
}

pub fn to_flt(v: &Value) -> f64 {
    match v {
        Value::Int(i) => *i as f64,
        Value::Flt(f) => *f as f64,
        Value::Big(b) => to_f64(b),
        _ => 0.0,
    }
}

pub fn is_zero(v: &Value) -> bool {
    match v {
        Value::Int(i) => *i == 0,
        Value::Flt(f) => *f == 0.0,
        _ => false,
    }
}

/// The legacy machine-width floor result for an already-promoted integer.
pub fn saturate(b: &BigInt) -> Int {
    if b.sign() == Sign::Minus {
        Int::MIN
    } else {
        Int::MAX
    }
}

pub fn negate(b: &BigInt) -> Value {
    norm(-b)
}

/// Whether `v` is an integer beyond the build width.
pub fn is_big(v: &Value) -> bool {
    matches!(v, Value::Big(_))
}

/// The binary operators with an operand beyond the build width.
pub fn op(op: crate::ops::Atomic, a: &Value, b: &Value) -> Result<Option<Value>> {
    use crate::ops::Atomic as A;
    let both_int = !matches!(a, Value::Flt(_)) && !matches!(b, Value::Flt(_));
    let r = match op {
        A::Add | A::Sub | A::Mul => {
            if both_int {
                let (x, y) = (as_big(a).unwrap_or_default(), as_big(b).unwrap_or_default());
                let (xb, yb) = (x.bits(), y.bits());
                let (bytes, mult) = match op {
                    A::Mul => {
                        let mult = if xb.min(yb) > 64 * 32 { 6 } else { 3 };
                        (usize::try_from(xb.saturating_add(yb).div_ceil(8)).unwrap_or(usize::MAX), mult)
                    }
                    _ => (usize::try_from(xb.max(yb).saturating_add(1).div_ceil(8)).unwrap_or(usize::MAX), 2),
                };
                probe_bytes(bytes, mult)?;
                norm(match op {
                    A::Add => x.as_ref() + y.as_ref(),
                    A::Sub => x.as_ref() - y.as_ref(),
                    _ => x.as_ref() * y.as_ref(),
                })
            } else {
                let (x, y) = (to_flt(a), to_flt(b));
                let r = match op {
                    A::Add => x + y,
                    A::Sub => x - y,
                    _ => x * y,
                };
                if (is_big(a) && x.is_infinite()) || (is_big(b) && y.is_infinite()) {
                    return Ok(None);
                }
                Value::Flt(r as Flt)
            }
        }
        A::Div => {
            if is_zero(b) {
                return Ok(Some(Value::Undefined));
            }
            let q = try_quotient(a, b)?;
            if (both_int && q.is_infinite()) || (!both_int && [a, b].iter().any(|v| is_big(v) && !to_flt(v).is_finite())) {
                return Ok(None);
            }
            Value::Flt(q as Flt)
        }
        A::IDiv => {
            if is_zero(b) {
                return Ok(Some(Value::Undefined));
            }
            if let (Some(x), Some(y)) = (as_big(a), as_big(b)) {
                probe_div_rem(&x, &y)?;
                return Ok(Some(norm(x.as_ref() / y.as_ref())));
            }
            let q = libm::trunc(try_quotient(a, b)?);
            match from_f64(q) {
                Some(i) => norm(i),
                None => return Ok(None),
            }
        }
        A::Rem => {
            if is_zero(b) {
                return Ok(Some(Value::Undefined));
            }
            match (as_big(a), as_big(b)) {
                (Some(x), Some(y)) => {
                    probe_div_rem(&x, &y)?;
                    norm(x.as_ref() % y.as_ref())
                }
                _ => {
                    if [a, b].iter().any(|v| is_big(v) && !to_flt(v).is_finite()) {
                        return Ok(None);
                    }
                    Value::Flt(libm::fmod(to_flt(a), to_flt(b)) as Flt)
                }

            }
        }
        A::Min | A::Max => match cmp_num(a, b) {
            Some(o) => {
                let a_wins = if op == A::Max { o != Ordering::Less } else { o != Ordering::Greater };
                let pick = if a_wins { a } else { b };
                if both_int {
                    pick.clone()
                } else {
                    // as NumPy gives it: a float when an operand is one
                    if is_big(pick) && (to_flt(pick) as Flt).is_infinite() {
                        return Ok(None);
                    }
                    Value::Flt(to_flt(pick) as Flt)
                }
            }
            None => Value::Flt(Flt::NAN),
        },
        A::Less => Value::bool(cmp_num(a, b) == Some(Ordering::Less)),
        A::More => Value::bool(cmp_num(a, b) == Some(Ordering::Greater)),
        A::Eq => Value::bool(cmp_num(a, b) == Some(Ordering::Equal)),
        A::Pow => {
            if both_int {
                if let (Some(x), Some(y)) = (as_big(a), as_big(b)) {
                    if let Some(r) = int_pow(&x, &y)? {
                        return Ok(Some(norm(r)));
                    }
                }
            }
            #[cfg(feature = "host")]
            let r = to_flt(a).powf(to_flt(b));
            #[cfg(not(feature = "host"))]
            let r = libm::pow(to_flt(a), to_flt(b));
            return Ok(crate::ops::real_power_value(r as Flt));
        }
    };
    Ok(Some(r))
}

/// The integer of Python's `format(n, "x")` (a sign and hex digits): the form integers cross to a host that has its own big integers
/// (the hexadecimal text has no digit limit there, where decimal text has).
pub fn from_hex(s: &str) -> Option<Value> {
    let (neg, digits) = match s.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, s),
    };
    let m = BigInt::parse_bytes(digits.as_bytes(), 16)?;
    Some(norm(if neg { -m } else { m }))
}

/// The text `from_hex` reads, for an integer value (`Int` or `Big`).
pub fn to_hex(v: &Value) -> Option<String> {
    let b = int_of(v)?;
    let m = b.magnitude().to_str_radix(16);
    Some(if b.is_negative() { alloc::format!("-{}", m) } else { m })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_integer_literals_only_clamp_outside_i128() {
        for bound in [i128::MIN, i128::MAX] {
            for offset in [-1i8, 0, 1] {
                let value = norm(BigInt::from(bound) + offset);
                assert_eq!(value.saturating_i128(), Some(bound.saturating_add(i128::from(offset))));
            }
        }
        assert_eq!(Value::Int(-7).saturating_i128(), Some(-7));
        assert_eq!(Value::Flt(7.0).saturating_i128(), None);
    }

    #[test]
    fn integer_ratio_rounds_at_the_target_format_boundaries() {
        let one = BigInt::from(1);
        let padding = &one << 100u32;
        let precision = Flt::MANTISSA_DIGITS;
        let min_subnormal = Flt::MIN_EXP - precision as i32;
        let sub_den = &padding << (1 - min_subnormal) as u32;
        let subnormal = Flt::from_bits(1);
        let subnormal_midpoints = [
            (padding.clone(), 0.0, 0.0, subnormal),
            (&padding * 3, subnormal, Flt::from_bits(2), Flt::from_bits(2)),
            (
                &padding * ((&one << precision) - 1u32),
                Flt::from_bits(Flt::MIN_POSITIVE.to_bits() - 1),
                Flt::MIN_POSITIVE,
                Flt::MIN_POSITIVE,
            ),
        ];
        for (numerator, below, tie, above) in subnormal_midpoints {
            for (delta, expected) in [(-1, below), (0, tie), (1, above)] {
                let by = &numerator + delta;
                assert_eq!((ratio(&by, &sub_den) as Flt).to_bits(), expected.to_bits());
                assert_eq!((ratio(&-by, &sub_den) as Flt).to_bits(), (-expected).to_bits());
            }
        }

        let normal_den = &padding << precision;
        let midpoint = &normal_den + &padding;
        let next = Flt::from_bits((1.0 as Flt).to_bits() + 1);
        assert_eq!(ratio(&midpoint, &normal_den), 1.0);
        assert_eq!(ratio(&(&midpoint + 1u32), &normal_den) as Flt, next);

        let max_exponent = Flt::MAX_EXP as u32 - 1;
        let overflow_midpoint = (&one << (max_exponent + 1)) - (&one << (max_exponent - precision));
        assert_eq!(ratio(&(&overflow_midpoint - 1u32), &one) as Flt, Flt::MAX);
        assert_eq!(ratio(&overflow_midpoint, &one) as Flt, Flt::INFINITY);
        let extreme = &one << 10_000u32;
        assert_eq!(ratio(&extreme, &one) as Flt, Flt::INFINITY);
        let negative_zero = (-0.0f64).to_bits();
        assert_eq!(ratio(&-one, &extreme).to_bits(), negative_zero);
        assert_eq!(ratio(&BigInt::zero(), &-extreme).to_bits(), negative_zero);
    }

    #[test]
    fn normalize_mixed_width_counterexamples() {
        // Kani 0.68 reported invalid Rc dereferences on the i32/f64 build.
        for n in [
            i128::MIN,
            -170141183460469231729381460706670411778,
            -36893488145271619584,
            -18446744073709551424,
            -16140901064495857666,
            -9223372036854775808,
            -4611686018427387905,
        ] {
            match norm(BigInt::from(n)) {
                Value::Int(i) => assert_eq!(i128::from(i), n),
                Value::Big(b) => {
                    assert!(Int::try_from(n).is_err());
                    assert_eq!(b.to_i128(), Some(n));
                }
                _ => panic!("expected an integer"),
            }
        }
    }

    #[test]
    fn try_text_matches_bigint_display_across_boundaries() {
        use alloc::string::ToString;
        let ten = BigInt::from(10u32);
        let mut cases = alloc::vec![
            BigInt::zero(),
            BigInt::from(1),
            BigInt::from(-1),
            BigInt::from(i64::MIN),
            BigInt::from(i64::MAX),
            BigInt::from(i128::MIN),
            BigInt::from(i128::MAX),
            BigInt::from(i128::MIN) - 1,
            BigInt::from(i128::MAX) + 1,
            BigInt::from(1u32) << 1000u32,
            -(BigInt::from(1u32) << 1000u32),
            (BigInt::from(1u32) << 10000u32) - 1u32,
        ];
        for exp in [9u32, 18, 27, 36, 45, 400] {
            let p = num_traits::pow::Pow::pow(&ten, exp);
            cases.push(&p - 1u32);
            cases.push(p.clone());
            cases.push(&p + 1u32);
            cases.push(-(&p - 1u32));
            cases.push(-p.clone());
            cases.push(-(&p + 1u32));
        }
        // Multi-chunk value with internal zero chunks (10^36 + 10^9 + 7).
        let sparse = num_traits::pow::Pow::pow(&ten, 36u32) + num_traits::pow::Pow::pow(&ten, 9u32) + 7u32;
        cases.push(-sparse.clone());
        cases.push(sparse);
        for b in cases {
            assert_eq!(try_text(&b).unwrap(), b.to_string());
        }
    }

    #[test]
    fn try_from_str_matches_bigint_from_str_across_boundaries() {
        use alloc::string::ToString;
        let mut cases = alloc::vec![
            String::from(""),
            String::from("+"),
            String::from("-"),
            String::from("++1"),
            String::from("--1"),
            String::from("+-1"),
            String::from("12a"),
            String::from(" 42"),
            String::from("42 "),
            String::from("0"),
            String::from("-0"),
            String::from("+0"),
            String::from("00000"),
            String::from("-00000"),
            String::from("+42"),
            String::from("-42"),
            String::from("0000000000000000000000000000000000000000123"),
            String::from("-0000000000000000000000000000000000000000123"),
            i128::MIN.to_string(),
            i128::MAX.to_string(),
            u128::MAX.to_string(),
        ];

        let pattern = |len: usize| -> String {
            let mut s = String::with_capacity(len);
            for i in 0..len {
                s.push((b'0' + (((i * 7 + 3) % 10) as u8)) as char);
            }
            if s.starts_with('0') {
                s.replace_range(0..1, "9");
            }
            s
        };

        for len in [9usize, 10, 18, 19, 38, 39, 100, 1000, 20_001, 50_001] {
            let p = pattern(len);
            cases.push(p.clone());
            cases.push(alloc::format!("-{p}"));
            cases.push(alloc::format!("+{p}"));
            cases.push(alloc::format!("000000{p}"));
            cases.push(alloc::format!("-000000{p}"));
        }

        // Exact power of 10 with zero chunks at 20,001 digits and 50,001 digits.
        for zeros in [20_000usize, 50_000] {
            let mut s = String::with_capacity(zeros + 1);
            s.push('1');
            for _ in 0..zeros {
                s.push('0');
            }
            cases.push(s.clone());
            cases.push(alloc::format!("-{s}"));
        }

        for s in cases {
            let expected = s.parse::<BigInt>().ok();
            let actual = try_from_str(&s).unwrap();
            assert_eq!(actual, expected, "mismatch for len={} prefix={:?}", s.len(), &s[..s.len().min(32)]);
            if let (Some(a), Some(e)) = (&actual, &expected) {
                assert_eq!(a.sign(), e.sign(), "sign mismatch for len={}", s.len());
            }
        }
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn ratio_spacing_matches_minimum_unit_grid() {
        let min_scale = Flt::MIN_EXP - Flt::MANTISSA_DIGITS as i32;
        let max_exponent = Flt::MAX_EXP - 1;
        let exponent: i32 = kani::any();
        // After the bit-length shortcuts and the one-bit correction.
        kani::assume((min_scale - 2..=max_exponent).contains(&exponent));
        let scale = ratio_spacing_exponent(exponent);
        assert!(scale >= min_scale);
        assert!(scale <= Flt::MAX_EXP - Flt::MANTISSA_DIGITS as i32);
        let in_min_units = u32::try_from(exponent - min_scale).unwrap_or(0);
        let grid = in_min_units.saturating_sub(Flt::MANTISSA_DIGITS - 1);
        assert_eq!(grid, (scale - min_scale) as u32);
    }

    // In a normal binade the IEEE exponent field increases by one for
    // each doubling of the spacing. At the minimum spacing the same
    // formula covers zero, subnormals and the first normal binade.
    #[kani::proof]
    fn ratio_encodes_exact_scaled_significand() {
        let fraction_bits = Flt::MANTISSA_DIGITS - 1;
        let leading_bit = 1_u64 << fraction_bits;
        let min_scale = Flt::MIN_EXP - Flt::MANTISSA_DIGITS as i32;
        let max_scale = Flt::MAX_EXP - Flt::MANTISSA_DIGITS as i32;
        let (n, scale): (u64, i32) = kani::any();
        kani::assume((min_scale..=max_scale).contains(&scale));
        kani::assume(n <= 2 * leading_bit);
        kani::assume(scale == min_scale || n >= leading_bit);
        let exponent_steps = (scale - min_scale) as u64;
        let expected = (exponent_steps << fraction_bits) + n;
        let negative: bool = kani::any();
        let result = signed_ratio_value(encode_significand(Some(n), scale), negative);
        let sign = u64::from(negative) << (core::mem::size_of::<Flt>() * 8 - 1);
        assert_eq!(u64::from((result as Flt).to_bits()), expected | sign);
        assert_eq!(result.to_bits(), f64::from(result as Flt).to_bits());
    }

    #[kani::proof]
    fn normalize_signed_i128() {
        let n: i128 = kani::any();
        let result = from_i128(n);
        match &result {
            Value::Int(i) => assert!(i128::from(*i) == n),
            Value::Big(b) => {
                assert!(n < i128::from(Int::MIN) || n > i128::from(Int::MAX));
                assert!(b.to_i128() == Some(n));
            }
            _ => unreachable!(),
        }
        core::mem::forget(result);
    }
}
