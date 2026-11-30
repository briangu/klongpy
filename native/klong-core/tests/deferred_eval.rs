#![cfg(feature = "std")]

use std::cell::Cell;
use std::rc::Rc;
use std::sync::{Arc, Barrier};

use klong_core::value::{defer_depth, defer_memory, max_nest};
use klong_core::{Config, Int, Interp, Kind, NoHooks, Value};

fn interp(max_nest: u32) -> Interp {
    Interp::new(
        Config {
            strict: 2,
            max_nest,
            ..Config::default()
        },
        Box::new(NoHooks),
    )
}

#[test]
fn another_thread_cannot_clear_a_pending_error_or_change_the_nesting_limit() {
    let overlap = Arc::new(Barrier::new(2));
    let worker_overlap = overlap.clone();
    let worker = std::thread::spawn(move || {
        let mut ip = interp(8);
        let limit = Rc::new(Cell::new(0));
        let observed = limit.clone();
        ip.register(
            ".pending",
            0,
            Rc::new(move |_, _| {
                defer_memory();
                worker_overlap.wait();
                worker_overlap.wait();
                observed.set(max_nest());
                Ok(Value::Int(1))
            }),
        );
        let kind = ip.run(".pending()", "worker").err().map(|e| e.kind);
        (kind, limit.get())
    });
    overlap.wait();
    let mut other = interp(20);
    let result = other.run("2", "other thread");
    overlap.wait();
    assert!(matches!(result, Ok(Some(Value::Int(2)))));

    let (kind, limit) = worker.join().unwrap();
    assert_eq!((kind, limit), (Some(Kind::Memory), 8));
}

#[test]
fn nested_interpreters_restore_the_parent_error_and_limit() {
    let mut outer = interp(8);
    let observed = Rc::new(Cell::new([0; 4]));
    let limits = observed.clone();
    outer.register(
        ".nested",
        0,
        Rc::new(move |_, _| {
            defer_memory();
            defer_depth();
            let mut inner = interp(20);
            let after_create = max_nest();
            inner.register(
                ".limit",
                0,
                Rc::new(|_, _| Ok(Value::Int(max_nest() as Int))),
            );
            let in_run = inner.run(".limit()", "inner run")?;
            let after_run = max_nest();
            let read = inner.global(".limit").unwrap();
            let in_apply = inner.apply(&read, Vec::new(), None)?;
            let after_apply = max_nest();
            assert!(matches!(in_run, Some(Value::Int(20))));
            assert!(matches!(in_apply, Value::Int(20)));
            limits.set([after_create, after_run, after_apply, max_nest()]);
            Ok(Value::Int(1))
        }),
    );

    let kind = outer.run(".nested()", "outer").err().map(|e| e.kind);
    assert_eq!((kind, observed.get()), (Some(Kind::Memory), [8; 4]));
}

#[test]
fn reentrant_run_of_the_same_interpreter_keeps_the_pending_error() {
    let mut ip = interp(8);
    ip.register(
        ".nested",
        0,
        Rc::new(|ip, _| {
            defer_depth();
            let nested = ip.run("2", "nested body").err().map(|e| e.kind);
            assert_eq!(nested, Some(Kind::Range));
            assert_eq!(max_nest(), 8);
            Ok(Value::Int(1))
        }),
    );

    assert!(matches!(
        ip.run(".nested()", "outer"),
        Ok(Some(Value::Int(1)))
    ));
}
