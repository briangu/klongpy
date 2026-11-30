//! Public observations at the evaluator boundary around a returning exact call.
use super::*;
use core::mem::ManuallyDrop;

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
fn exact_call_result_survives_eval_context() {
    let mut ip = ManuallyDrop::new(Interp::new(Config { strict: 2, ..Config::default() }, Box::new(NoHooks)));
    let current = Rc::new(crate::error::Source { name: String::new(), text: "current".into() });
    let previous = Rc::new(crate::error::Source { name: String::new(), text: "previous".into() });
    let mut tree = Tree::new(Some(Rc::clone(&current)));
    let node = tree.add(Node::Sym(SymId(0)), (2, 5));
    let tree = ManuallyDrop::new(Rc::new(tree));
    let depth: u32 = kani::any();
    kani::assume(depth < ip.cfg.max_depth);
    ip.depth = depth;

    let value: crate::Int = kani::any();
    let fail: bool = kani::any();
    let prior_span: Option<(u32, u32)> = kani::any();
    let mut error = Error::range("exact result exceeds the integer width of this build");
    error.span = prior_span;
    if prior_span.is_some() {
        error.source = Some(Rc::clone(&previous));
    }
    let original = &*error as *const crate::error::ErrorData;
    let mut called = false;
    let result = ManuallyDrop::new(ip.eval_with(&tree, node, false, |ip| {
        assert_eq!(ip.depth, depth + 1);
        called = true;
        if fail { Err(error) } else { Ok(Value::Int(value)) }
    }));
    assert!(called);
    assert_eq!(ip.depth, depth);
    match &*result {
        Ok(Value::Int(n)) => assert!(!fail && *n == value),
        Err(e) => {
            assert!(fail && core::ptr::eq(&**e, original));
            assert!(e.kind == Kind::Range);
            assert!(e.span == prior_span.or(Some((2, 5))));
            let expected = if prior_span.is_some() { &previous } else { &current };
            assert!(e.source.as_ref().is_some_and(|s| Rc::ptr_eq(s, expected)));
        }
        _ => panic!("exact result changed tag"),
    }
}
