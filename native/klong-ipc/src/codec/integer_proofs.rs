//! Wire-value obligations for the production signed-long codec.
use super::*;
use core::mem::ManuallyDrop;
use klong_core::{Kind, SymId};

#[cfg(feature = "int32")]
const _: () = assert!(Int::BITS == 32);

fn unexpected_intern(_: &mut Interner, _: &str) -> SymId {
    panic!("integer objects do not intern names")
}

fn unexpected_symbol_name(_: &Interner, _: SymId) -> &str {
    panic!("integer objects do not look up names")
}

fn omit_diagnostic_text(
    _: &mut dyn core::fmt::Write,
    _: core::fmt::Arguments<'_>,
) -> core::fmt::Result {
    Ok(())
}

fn signed_word(wire: &[u8], little: bool) -> i64 {
    let byte = |i| u64::from(wire[if little { i } else { 7 - i }]);
    (byte(0)
        | (byte(1) << 8)
        | (byte(2) << 16)
        | (byte(3) << 24)
        | (byte(4) << 32)
        | (byte(5) << 40)
        | (byte(6) << 48)
        | (byte(7) << 56)) as i64
}

fn fits(value: i64) -> bool {
    i64::from(Int::MIN) <= value && value <= i64::from(Int::MAX)
}

#[kani::proof]
#[kani::stub(Interner::intern, unexpected_intern)]
#[kani::stub(core::fmt::write, omit_diagnostic_text)]
fn signed_long_atom_keeps_wire_value_or_reports_range() {
    let bytes: [u8; 8] = kani::any();
    let little: bool = kani::any();
    let expected = signed_word(&bytes, little);
    let mut syms = ManuallyDrop::new(Interner::empty_for_verification());
    let mut decoder = Decoder {
        buf: &bytes,
        pos: 0,
        little,
        syms: &mut syms,
    };
    let actual = ManuallyDrop::new(decoder.atom(7));
    assert_eq!(decoder.pos, bytes.len());
    if fits(expected) {
        assert!(
            matches!(&*actual, Ok(Value::Int(n)) if i64::from(*n) == expected),
            "long atom preserves the original signed wire value"
        );
    } else {
        assert!(
            matches!(&*actual, Err(DecodeError::Value(error)) if error.kind == Kind::Range),
            "an out-of-width long atom signals a value range error"
        );
    }
}

#[kani::proof]
#[kani::stub(Interner::intern, unexpected_intern)]
#[kani::stub(core::fmt::write, omit_diagnostic_text)]
fn signed_long_vector_keeps_both_wire_values_or_reports_range() {
    if kani::any() {
        check_vector::<true>();
    } else {
        check_vector::<false>();
    }
}

fn check_vector<const LITTLE: bool>() {
    let raw: [u8; 16] = kani::any();
    let expected = [
        signed_word(&raw[..8], LITTLE),
        signed_word(&raw[8..], LITTLE),
    ];
    let mut bytes = [0_u8; 21];
    bytes[0] = kani::any(); // Vector attribute does not change the integer payload.
    bytes[if LITTLE { 1 } else { 4 }] = 2;
    bytes[5..].copy_from_slice(&raw);
    let mut syms = ManuallyDrop::new(Interner::empty_for_verification());
    let mut decoder = Decoder {
        buf: &bytes,
        pos: 0,
        little: LITTLE,
        syms: &mut syms,
    };
    let actual = ManuallyDrop::new(decoder.vector(7));
    assert_eq!(decoder.pos, bytes.len());
    if fits(expected[0]) && fits(expected[1]) {
        let Ok(Value::Ints(values)) = &*actual else {
            panic!("two longs decode to a packed integer vector")
        };
        assert!(values.rank() == 1);
        assert!(
            matches!(values.data.as_slice(), [a, b] if i64::from(*a) == expected[0] && i64::from(*b) == expected[1]),
            "long vector preserves both signed wire fields in order"
        );
    } else {
        assert!(
            matches!(&*actual, Err(DecodeError::Value(error)) if error.kind == Kind::Range),
            "an out-of-width vector field signals a value range error"
        );
    }
}

#[kani::proof]
#[kani::stub(Interner::name, unexpected_symbol_name)]
fn integer_atom_writes_machine_tag_and_little_endian_bytes() {
    let value: Int = kani::any();
    let syms = ManuallyDrop::new(Interner::empty_for_verification());
    let mut out = ManuallyDrop::new(Vec::new());
    let actual = ManuallyDrop::new(
        Encoder {
            syms: &syms,
            out: &mut out,
        }
        .int_atom(value),
    );
    assert!(actual.is_ok());
    let width = core::mem::size_of::<Int>();
    let tag = if width == 4 { 0xfa } else { 0xf9 };
    assert!(out.len() == 1 + width && out[0] == tag);
    let byte = usize::from(kani::any::<u8>());
    kani::assume(byte < width);
    let expected = (i64::from(value) as u64 >> (8 * byte)) as u8;
    assert!(
        out[1 + byte] == expected,
        "integer atom writes the exact little-endian octet"
    );
}
