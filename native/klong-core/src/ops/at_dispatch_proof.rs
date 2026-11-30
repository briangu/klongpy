use super::*;
use alloc::boxed::Box;
use core::mem::ManuallyDrop;
use core::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, Ordering::Relaxed};

use crate::error::ErrorData;
use crate::{Config, NoHooks};

static ROW: AtomicPtr<Arr<Int>> = AtomicPtr::new(core::ptr::null_mut());
static FIELD: AtomicBool = AtomicBool::new(false);
static CALLED: AtomicBool = AtomicBool::new(false);
static ANSWER: AtomicI64 = AtomicI64::new(0);
static FAIL: AtomicBool = AtomicBool::new(false);
static RETURNED_ERROR: AtomicPtr<ErrorData> = AtomicPtr::new(core::ptr::null_mut());

fn observe_index(row: &Value, position: &Value) -> Result<Value> {
    assert!(matches!(row, Value::Ints(a) if core::ptr::eq(Rc::as_ptr(a), ROW.load(Relaxed))));
    assert!(matches!(position, Value::Int(i) if *i == Int::from(FIELD.load(Relaxed))));
    assert!(!CALLED.swap(true, Relaxed));
    if FAIL.load(Relaxed) {
        let mut err = Error::range("index observer");
        RETURNED_ERROR.store(&mut *err, Relaxed);
        Err(err)
    } else {
        Ok(Value::Int(ANSWER.load(Relaxed) as Int))
    }
}

fn unexpected_apply(_: &mut Interp, _: &Value, _: Value) -> Result<Value> {
    panic!("packed row routed to function application");
}

fn unexpected_string_index(_: &Value, _: &Value) -> Result<Value> {
    panic!("packed row routed to nested string indexing");
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
#[kani::stub(index, observe_index)]
#[kani::stub(Interp::apply_at, unexpected_apply)]
#[kani::stub(index_string_nested, unexpected_string_index)]
fn at_dispatch_routes_packed_integer_field_to_index() {
    let mut ip = ManuallyDrop::new(Interp::new(
        Config {
            strict: 2,
            ..Config::default()
        },
        Box::new(NoHooks),
    ));
    let price: Int = kani::any();
    let quantity: Int = kani::any();
    let row = ManuallyDrop::new(Rc::new(Arr::vec(alloc::vec![price, quantity])));
    ROW.store(Rc::as_ptr(&row).cast_mut(), Relaxed);
    let second: bool = kani::any();
    let fail: bool = kani::any();
    let answer: Int = kani::any();
    FIELD.store(second, Relaxed);
    FAIL.store(fail, Relaxed);
    ANSWER.store(i64::from(answer), Relaxed);
    CALLED.store(false, Relaxed);
    RETURNED_ERROR.store(core::ptr::null_mut(), Relaxed);

    let op = by_id(SymId(FIRST_OP + 12)).unwrap();
    assert!(op.glyph == "@" && op.atomic.is_none());
    assert!(core::ptr::fn_addr_eq(op.dyad.unwrap(), d_at as DyadFn));
    let result = ManuallyDrop::new(d_at(
        &mut ip,
        Value::Ints(Rc::clone(&row)),
        Value::Int(Int::from(second)),
    ));
    assert!(CALLED.load(Relaxed));
    if fail {
        let expected = RETURNED_ERROR.load(Relaxed);
        assert!(!expected.is_null());
        assert!(
            matches!(&*result, Err(e) if e.kind == Kind::Range && core::ptr::eq(&**e, expected))
        );
    } else {
        assert!(matches!(&*result, Ok(Value::Int(i)) if *i == answer));
    }
}

fn omit_diagnostic_text(
    _: &mut dyn core::fmt::Write,
    _: core::fmt::Arguments<'_>,
) -> core::fmt::Result {
    Ok(())
}

fn check_selected_field<const PACKED: bool>() {
    let cells: [Int; 4] = kani::any();
    let ordinal = usize::from(kani::any::<bool>());
    let column = usize::from(kani::any::<bool>());
    let rows = if PACKED {
        Value::Ints(Rc::new(Arr::shaped(cells.to_vec(), &[2, 2])))
    } else {
        Value::raw_list(alloc::vec![
            Value::ints(cells[..2].to_vec()),
            Value::ints(cells[2..].to_vec()),
        ])
        .expect("two shallow rows")
    };
    let rows = ManuallyDrop::new(rows);
    let row = ManuallyDrop::new(rows.item(ordinal));
    let Value::Ints(fields) = &*row else {
        panic!("row selection returns a packed integer pair")
    };
    assert!(fields.rank() == 1 && fields.len() == 2);
    let mut ip = ManuallyDrop::new(Interp::new(
        Config {
            strict: 2,
            ..Config::default()
        },
        Box::new(NoHooks),
    ));
    let operator = by_id(SymId(FIRST_OP + 12)).unwrap();
    assert!(operator.glyph == "@" && operator.atomic.is_none());
    assert!(core::ptr::fn_addr_eq(
        operator.dyad.unwrap(),
        d_at as DyadFn
    ));
    let result = ManuallyDrop::new(d_at(
        &mut ip,
        Value::Ints(Rc::clone(fields)),
        Value::Int(column as Int),
    ));
    assert!(
        matches!(&*result, Ok(Value::Int(n)) if *n == cells[2 * ordinal + column]),
        "row selection and scalar @ return the requested integer field"
    );
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
#[kani::stub(Interp::apply_at, unexpected_apply)]
#[kani::stub(index_string_nested, unexpected_string_index)]
#[kani::stub(core::fmt::write, omit_diagnostic_text)]
fn packed_history_field_survives_registered_at() {
    check_selected_field::<true>();
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
#[kani::stub(Interp::apply_at, unexpected_apply)]
#[kani::stub(index_string_nested, unexpected_string_index)]
#[kani::stub(core::fmt::write, omit_diagnostic_text)]
fn generic_history_field_survives_registered_at() {
    check_selected_field::<false>();
}
