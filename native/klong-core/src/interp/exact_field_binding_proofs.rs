use super::*;
use alloc::rc::Rc;
use core::mem::ManuallyDrop;
use core::sync::atomic::{AtomicBool, Ordering::Relaxed};

static SECOND: AtomicBool = AtomicBool::new(false);

fn unexpected_apply(_: &mut Interp, _: &Value, _: Value) -> Result<Value> {
    panic!("packed row routed to application")
}

fn omit_text(_: &mut dyn core::fmt::Write, _: core::fmt::Arguments<'_>) -> core::fmt::Result {
    Ok(())
}

#[kani::proof]
#[kani::stub(crate::sym::Interner::new, crate::sym::Interner::empty)]
#[kani::stub(Interp::apply_at, unexpected_apply)]
#[kani::stub(core::fmt::write, omit_text)]
#[kani::unwind(6)]
fn one_history_row_field_binds_collects_and_restores_real_slots() {
    let (total, price, quantity): (crate::Int, crate::Int, crate::Int) = kani::any();
    let second: bool = kani::any();
    let packed: bool = kani::any();
    SECOND.store(second, Relaxed);
    let mut owned = ManuallyDrop::new(Interp::new(
        Config { strict: 2, ..Config::default() },
        Box::new(crate::NoHooks),
    ));
    let ip = &mut *owned;
    ip.slots.try_reserve_exact(2).unwrap();
    ip.arg(0, sym::X, Value::Int(total)).unwrap();
    let history = ManuallyDrop::new(if packed {
        Value::Ints(Rc::new(crate::value::Arr::shaped(
            alloc::vec![price, quantity],
            &[1, 2],
        )))
    } else {
        Value::raw_list(alloc::vec![Value::ints(alloc::vec![price, quantity])]).unwrap()
    });
    let row = ManuallyDrop::new(history.item(0));
    let Value::Ints(row) = &*row else { panic!("history item must be a packed row") };
    assert!(row.rank() == 1 && row.len() == 2);
    let field = usize::from(second);
    let selected = ManuallyDrop::new(crate::ops::kani_d_at(
        ip,
        Value::Ints(Rc::clone(row)),
        Value::Int(field as crate::Int),
    ));
    let Ok(Value::Int(value)) = &*selected else { panic!("integer field expected") };
    let expected = if second { quantity } else { price };
    assert_eq!(*value, expected);
    ip.arg(0, sym::X, Value::Int(*value)).unwrap();
    let args = ManuallyDrop::new(Interp::native_args(&ip.slots, 1).unwrap());
    assert!(matches!(args.as_slice(), [Value::Int(n)] if *n == expected));
    ip.drop_args(1);
    assert!(matches!(ip.slots.as_slice(), [(sym::X, Some(Value::Int(n)))] if *n == total));
}

fn check_bound_field_stage<const FIELD: usize>() {
    assert!(FIELD < 2);
    let (total, price, quantity): (crate::Int, crate::Int, crate::Int) = kani::any();
    let packed: bool = kani::any();
    let mut owned = ManuallyDrop::new(Interp::new(
        Config { strict: 2, ..Config::default() },
        Box::new(crate::NoHooks),
    ));
    let ip = &mut *owned;
    ip.slots.try_reserve_exact(3).unwrap();
    ip.arg(0, sym::X, Value::Int(total)).unwrap();
    if FIELD == 1 {
        ip.arg(0, sym::X, Value::Int(price)).unwrap();
    }

    let history = ManuallyDrop::new(if packed {
        Value::Ints(Rc::new(crate::value::Arr::shaped(
            alloc::vec![price, quantity],
            &[1, 2],
        )))
    } else {
        Value::raw_list(alloc::vec![Value::ints(alloc::vec![price, quantity])]).unwrap()
    });
    let row = ManuallyDrop::new(history.item(0));
    let Value::Ints(row) = &*row else { panic!("history item must be a packed row") };
    let selected = ManuallyDrop::new(crate::ops::kani_d_at(
        ip,
        Value::Ints(Rc::clone(row)),
        Value::Int(FIELD as crate::Int),
    ));
    let Ok(Value::Int(value)) = &*selected else { panic!("integer field expected") };
    ip.arg(FIELD, if FIELD == 0 { sym::X } else { sym::Y }, Value::Int(*value))
        .unwrap();

    if FIELD == 0 {
        assert!(matches!(ip.slots.as_slice(), [
            (sym::X, Some(Value::Int(a))),
            (sym::X, Some(Value::Int(b))),
        ] if *a == total && *b == price));
    } else {
        assert!(matches!(ip.slots.as_slice(), [
            (sym::X, Some(Value::Int(a))),
            (sym::X, Some(Value::Int(b))),
            (sym::Y, Some(Value::Int(c))),
        ] if *a == total && *b == price && *c == quantity));
    }
}

#[kani::proof]
#[kani::stub(crate::sym::Interner::new, crate::sym::Interner::empty)]
#[kani::stub(Interp::apply_at, unexpected_apply)]
#[kani::stub(core::fmt::write, omit_text)]
#[kani::unwind(6)]
fn field_zero_binds_price_above_total() {
    check_bound_field_stage::<0>();
}

#[kani::proof]
#[kani::stub(crate::sym::Interner::new, crate::sym::Interner::empty)]
#[kani::stub(Interp::apply_at, unexpected_apply)]
#[kani::stub(core::fmt::write, omit_text)]
#[kani::unwind(6)]
fn field_one_binds_quantity_above_total_price() {
    check_bound_field_stage::<1>();
}
