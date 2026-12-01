#![cfg(feature = "tables")]
//! Hardening tests for `Table::from_source`, `column_at`, projection alignment, and read-only enforcement.
use std::cell::Cell;
use std::rc::Rc;

use klong_core::table::Table;
use klong_core::value::Ext;
use klong_core::{Config, Interp, Kind, NoHooks, Value};

#[test]
fn file_backed_table_lazy_loads_caches_and_drops_borrow_before_loader() {
    let calls = Rc::new(Cell::new(0usize));
    let calls_cl = calls.clone();
    let table_slot: Rc<std::cell::RefCell<Option<Value>>> = Rc::new(std::cell::RefCell::new(None));
    let slot_cl = table_slot.clone();

    let table = Table::from_source(
        vec![Value::text("a").unwrap(), Value::text("b").unwrap()],
        3,
        move |idx| {
            calls_cl.set(calls_cl.get() + 1);
            // Verify `column_at` dropped its borrow of `TableData` before calling `load`.
            if let Some(val) = slot_cl.borrow().as_ref() {
                if let Some(t) = Table::from_value(val) {
                    assert_eq!(t.data().row_count(), 3);
                }
            }
            match idx {
                0 => Ok(Value::ints(vec![10, 20, 30])),
                1 => Ok(Value::flts(vec![1.5, 2.5, 3.5])),
                _ => unreachable!(),
            }
        },
    )
    .unwrap();

    let val = table.into_value();
    *table_slot.borrow_mut() = Some(val.clone());
    let t = Table::from_value(&val).unwrap();

    let mut ip = Interp::new(Config::default(), Box::new(NoHooks));
    assert_eq!(calls.get(), 0);
    assert_eq!(ip.format(&t.column("a").unwrap()), "[10 20 30]");
    assert_eq!(calls.get(), 1);
    // Second read hits cache, does not invoke loader again.
    assert_eq!(ip.format(&t.column("a").unwrap()), "[10 20 30]");
    assert_eq!(calls.get(), 1);

    // Projection alignment & schema preservation.
    let proj_keys = Value::from_items(vec![
        Value::text("b").unwrap(),
        Value::text("a").unwrap(),
        Value::text("missing").unwrap(),
    ])
    .unwrap();
    let projected = t.find(&mut ip, &proj_keys).unwrap().unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(projected.len(), Some(3));
    assert_eq!(ip.format(&projected.item(0)), "[1.5 2.5 3.5]");
    assert_eq!(ip.format(&projected.item(1)), "[10 20 30]");
    assert!(matches!(projected.item(2), Value::Undefined));

    let schema = t.schema().unwrap().unwrap();
    assert_eq!(ip.format(&schema), "[\"a\" \"b\"]");
}

#[test]
fn file_backed_table_rejects_duplicates_length_mismatch_and_writes() {
    let dup = Table::from_source(
        vec![Value::text("x").unwrap(), Value::text("x").unwrap()],
        2,
        |_| Ok(Value::ints(vec![1, 2])),
    );
    assert_eq!(dup.err().unwrap().kind, Kind::Shape);

    let bad_len = Table::from_source(vec![Value::text("x").unwrap()], 3, |_| {
        Ok(Value::ints(vec![1, 2]))
    })
    .unwrap();
    let err = match bad_len.column("x") {
        Err(e) => e,
        Ok(_) => panic!("expected length mismatch error"),
    };
    assert_eq!(err.kind, Kind::Shape);
    assert!(err.message.contains("length changed"));

    let ro = Table::from_source(vec![Value::text("x").unwrap()], 2, |_| {
        Ok(Value::ints(vec![1, 2]))
    })
    .unwrap();
    let names = Value::from_items(vec![Value::text("x").unwrap()]).unwrap();
    let err_idx = match ro.set_index(&names) {
        Err(e) => e,
        Ok(_) => panic!("expected read-only error"),
    };
    assert_eq!(err_idx.kind, Kind::Type);
    assert_eq!(ro.try_reset_index().unwrap_err().kind, Kind::Type);
    let pair = Value::from_items(vec![Value::text("y").unwrap(), Value::ints(vec![3, 4])]).unwrap();
    assert_eq!(ro.join_column(&pair).unwrap_err().kind, Kind::Type);
    assert_eq!(
        ro.set_column(Value::text("x").unwrap(), Value::ints(vec![5, 6]))
            .unwrap_err()
            .kind,
        Kind::Type
    );
    assert_eq!(ro.insert(&Value::ints(vec![9])).unwrap_err().kind, Kind::Type);
}
