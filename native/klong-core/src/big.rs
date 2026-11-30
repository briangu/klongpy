//! Integers beyond the build width (feature `bigint`).
//!
//! KlongPy's integers are Python's: an operand beyond 64 bits makes `+ - * < > = | &` and the scalar `^` of two integers exact. The
//! native runtime keeps ordinary integers as machine integers and adds one value kind, `Value::Big`, used only for a value that does not
//! fit `Int`; every result that fits goes back to `Value::Int` (`norm`).
use alloc::rc::Rc;
use alloc::string::String;
use core::cmp::Ordering;
use num_bigint::{BigInt, Sign};
use num_traits::{Signed, ToPrimitive, Zero};

use crate::error::Result;
use crate::value::{Flt, Int, Value};

pub type Big = Rc<BigInt>;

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

pub fn from_str(d: &str) -> Option<BigInt> {
    d.parse::<BigInt>().ok()
}

/// The integer value of `Int` and `Big`.
pub fn int_of(v: &Value) -> Option<BigInt> {
    match v {
        Value::Int(i) => Some(BigInt::from(*i)),
        Value::Big(b) => Some((**b).clone()),
        _ => None,
    }
}

pub fn text(b: &BigInt) -> String {
    use alloc::string::ToString;
    b.to_string()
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

/// `a^b` for two integers, exact while the result stays within `EXACT_POWER_BITS` bits (`None`: use floats).
pub fn int_pow(a: &BigInt, b: &BigInt) -> Option<BigInt> {
    if *a == BigInt::from(1) || *a == BigInt::from(-1) {
        return Some(if b.bit(0) { a.clone() } else { BigInt::from(1) });
    }
    if b.is_negative() {
        return None;
    }
    if a.is_zero() {
        return Some(if b.is_zero() { BigInt::from(1) } else { BigInt::zero() });
    }
    let e = b.to_u64()?;
    if a.bits().checked_mul(e)? > EXACT_POWER_BITS {
        return None;
    }
    Some(num_traits::pow::Pow::pow(a, e))
}

/// `a%b` as a float, for numbers of which one is `Big`.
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
                let (x, y) = (int_of(a).unwrap_or_default(), int_of(b).unwrap_or_default());
                norm(match op {
                    A::Add => x + y,
                    A::Sub => x - y,
                    _ => x * y,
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
            let q = quotient(a, b);
            if (both_int && q.is_infinite()) || (!both_int && [a, b].iter().any(|v| is_big(v) && !to_flt(v).is_finite())) {
                return Ok(None);
            }
            Value::Flt(q as Flt)
        }
        A::IDiv => {
            if is_zero(b) {
                return Ok(Some(Value::Undefined));
            }
            if let (Some(x), Some(y)) = (int_of(a), int_of(b)) {
                return Ok(Some(norm(x / y)));
            }
            let q = libm::trunc(quotient(a, b));
            match from_f64(q) {
                Some(i) => norm(i),
                None => return Ok(None),
            }
        }
        A::Rem => {
            if is_zero(b) {
                return Ok(Some(Value::Undefined));
            }
            match (int_of(a), int_of(b)) {
                (Some(x), Some(y)) => norm(x % y),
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
                if let (Some(x), Some(y)) = (int_of(a), int_of(b)) {
                    if let Some(r) = int_pow(&x, &y) {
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
