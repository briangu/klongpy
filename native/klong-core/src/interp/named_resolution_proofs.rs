use super::*;
use core::mem::ManuallyDrop;

const STEP: SymId = SymId(4);

fn plain_step_name(_: &Interner, id: SymId) -> &str {
    assert_eq!(id, STEP);
    "step"
}

fn unexpected_qualified(_: &mut Interp, _: SymId, _: SymId) -> Result<Value> {
    panic!("step is unqualified")
}

fn unexpected_module(_: &Interp, _: SymId) -> Option<Value> {
    panic!("this lookup is in the plain module")
}

fn unexpected_classic_scope(_: &Interp, _: SymId) -> Option<SymId> {
    panic!("there is only one plain scope")
}

fn unexpected_alias(_: &mut Interp, _: &Value, _: SymId) -> Result<bool> {
    panic!("any initialized binding is directly callable code")
}

fn unexpected_lazy(_: &mut Interp, _: &crate::value::Lazy) -> Result<Option<(Value, u8)>> {
    panic!("the fixture is a resident code tree")
}

fn unexpected_body(_: &Interp, _: &Rc<Tree>, _: NodeId) -> Value {
    panic!("the missing name has no function body")
}

fn named_step() -> Value {
    let empty = Range { start: 0, len: 0 };
    let mut tree = Tree::new(None);
    tree.extra = alloc::vec![5, 6];
    tree.nodes = alloc::vec![
        Node::Fn {
            a: NodeId(1),
            args: empty,
            has_args: false,
            arity: 2,
            call: false,
            literal: false
        },
        Node::Body {
            stmts: empty,
            locals: empty,
            params: Range { start: 0, len: 2 },
            has_params: true
        },
    ];
    Value::Fn(Rc::new(Func::code(Rc::new(tree), NodeId(0))))
}

fn fixture(
    global_present: bool,
    local: u8,
    hide_local: bool,
) -> (
    ManuallyDrop<Interp>,
    ManuallyDrop<Value>,
    ManuallyDrop<Value>,
) {
    let mut ip = ManuallyDrop::new(Interp::new(
        Config {
            strict: 2,
            ..Config::default()
        },
        Box::new(NoHooks),
    ));
    let global = ManuallyDrop::new(named_step());
    let local_code = ManuallyDrop::new(named_step());
    ip.globals = alloc::vec![
        None,
        None,
        None,
        None,
        global_present.then(|| (*global).clone())
    ];
    if local != 0 {
        let ip = &mut *ip;
        ip.slots.push((
            STEP,
            if local == 2 {
                Some((*local_code).clone())
            } else {
                None
            },
        ));
        ip.shadow = alloc::vec![0; 5];
        ip.frames
            .push(FrameRef::enter(&ip.slots, &mut ip.shadow, 1, 1));
        ip.lex_base = usize::from(hide_local);
    }
    (ip, global, local_code)
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
#[kani::stub(Interner::name, plain_step_name)]
#[kani::stub(Interp::qual_get, unexpected_qualified)]
#[kani::stub(Interp::module_var, unexpected_module)]
#[kani::stub(Interp::resolve_global, unexpected_classic_scope)]
fn ready_step_lookup_respects_visible_shadow_and_missing_binding() {
    let global_present: bool = kani::any();
    let local: u8 = kani::any();
    kani::assume(local <= 2);
    let hide_local: bool = kani::any();
    let (mut ip, global, local_code) = fixture(global_present, local, hide_local);
    let found = ManuallyDrop::new(ip.lookup(STEP));
    if local != 0 && !hide_local {
        if local == 1 {
            assert!(matches!(&*found, Err(e) if e.kind == Kind::Name));
        } else {
            let Value::Fn(expected) = &*local_code else {
                panic!("expected local code")
            };
            assert!(matches!(&*found, Ok(Some(Value::Fn(f))) if Rc::ptr_eq(f, expected)));
        }
    } else if global_present {
        let Value::Fn(expected) = &*global else {
            panic!("expected global code")
        };
        assert!(matches!(&*found, Ok(Some(Value::Fn(f))) if Rc::ptr_eq(f, expected)));
    } else {
        assert!(matches!(&*found, Ok(None)));
    }
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
#[kani::stub(Interner::name, plain_step_name)]
#[kani::stub(Interp::qual_get, unexpected_qualified)]
#[kani::stub(Interp::module_var, unexpected_module)]
#[kani::stub(Interp::resolve_global, unexpected_classic_scope)]
#[kani::stub(Interp::names_function, unexpected_alias)]
#[kani::stub(Interp::lazy_next, unexpected_lazy)]
#[kani::stub(Interp::node_value, unexpected_body)]
fn missing_unqualified_step_fails_resolution_before_binding() {
    let mut ip = ManuallyDrop::new(Interp::new(
        Config {
            strict: 2,
            ..Config::default()
        },
        Box::new(NoHooks),
    ));
    let mut value = ManuallyDrop::new(Value::Sym(STEP));
    let mut layers = ManuallyDrop::new(alloc::vec![Layer::Vals(alloc::vec![
        Value::Int(0),
        Value::Undefined
    ])]);
    let (mut arity, mut node) = (2, false);
    let status =
        ManuallyDrop::new(ip.resolve(&mut value, &mut layers, &mut arity, &mut node, true));
    assert!(matches!(&*status, Err(e) if e.kind == Kind::Name));
    assert!(matches!(&*value, Value::Sym(STEP)) && arity == 2 && !node);
    assert!(
        matches!(layers.as_slice(), [Layer::Vals(args)] if matches!(args.as_slice(), [Value::Int(0), Value::Undefined]))
    );
}

fn retain_replaced_body_cache_entry(
    slot: &mut Option<(usize, NodeId, Value)>,
    entry: (usize, NodeId, Value),
) {
    // The cold fixture starts with no old value. Preserve replacement while
    // keeping recursive destructor paths out of this Kani slice.
    assert!(slot.is_none());
    core::mem::forget(core::mem::replace(slot, Some(entry)));
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
#[kani::stub(Interp::store_body_cache_entry, retain_replaced_body_cache_entry)]
fn named_body_node_value_keeps_identity_on_cache_fill_and_hit() {
    let ip = ManuallyDrop::new(Interp::new(Config::default(), Box::new(NoHooks)));
    let code = ManuallyDrop::new(named_step());
    let Value::Fn(code) = &*code else {
        panic!("expected code")
    };
    let Func::Code { tree, .. } = &**code else {
        panic!("expected a resident code tree")
    };
    let cold = ManuallyDrop::new(ip.node_value(tree, NodeId(1)));
    let warm = ManuallyDrop::new(ip.node_value(tree, NodeId(1)));
    let (Value::Fn(cold), Value::Fn(warm)) = (&*cold, &*warm) else {
        panic!("expected resident bodies")
    };
    let Func::Code {
        tree: body_tree,
        node: NodeId(1),
        callback: None,
    } = &**cold
    else {
        panic!("expected the named body node")
    };
    assert!(Rc::ptr_eq(tree, body_tree) && Rc::ptr_eq(cold, warm));
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
fn named_body_node_value_preserves_warm_cache_entry() {
    let ip = ManuallyDrop::new(Interp::new(Config::default(), Box::new(NoHooks)));
    let code = ManuallyDrop::new(named_step());
    let Value::Fn(code) = &*code else {
        panic!("expected code")
    };
    let Func::Code { tree, .. } = &**code else {
        panic!("expected a resident code tree")
    };
    let body = ManuallyDrop::new(Rc::new(Func::code(Rc::clone(tree), NodeId(1))));
    let entry = (
        Rc::as_ptr(tree) as usize,
        NodeId(1),
        Value::Fn(Rc::clone(&body)),
    );
    core::mem::forget(core::mem::replace(
        &mut ip.body_cache.borrow_mut()[0],
        Some(entry),
    ));
    let observed = ManuallyDrop::new(ip.node_value(tree, NodeId(1)));
    assert!(matches!(&*observed, Value::Fn(actual) if Rc::ptr_eq(actual, &body)));
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
#[kani::stub(Interp::qual_get, unexpected_qualified)]
#[kani::stub(Interp::module_var, unexpected_module)]
#[kani::stub(Interp::resolve_global, unexpected_classic_scope)]
fn named_frame_lookup_retains_registered_native_identity() {
    const TOTAL: SymId = SymId(5);
    const ROW: SymId = SymId(6);
    const ADD: SymId = SymId(7);
    const MUL: SymId = SymId(8);
    let mut owned = ManuallyDrop::new(Interp::new(
        Config { strict: 2, ..Config::default() }, Box::new(NoHooks),
    ));
    let ip = &mut *owned;
    let add: NativeFn = Rc::new(|_, _| Ok(Value::Int(1)));
    let mul: NativeFn = Rc::new(|_, _| Ok(Value::Int(2)));
    let stored = |id, callback| Some(Value::Fn(Rc::new(Func::native(id, 2, callback))));
    ip.globals = Vec::from([
        None, None, None, None, None, None, None,
        stored(ADD, add.clone()), stored(MUL, mul.clone()),
    ]);
    let (total, price, quantity): (crate::Int, crate::Int, crate::Int) = kani::any();
    ip.slots = Vec::from([
        (TOTAL, Some(Value::Int(total))),
        (ROW, Some(Value::ints(Vec::from([price, quantity])))),
        (sym::DOT_F, Some(named_step())),
    ]);
    ip.shadow = Vec::from([0; 9]);
    ip.frames.push(FrameRef::enter(&ip.slots, &mut ip.shadow, 3, 2));
    let mut check = |callee, expected: &NativeFn| {
        let resolved = ManuallyDrop::new(ip.lookup(callee));
        let Ok(Some(Value::Fn(func))) = &*resolved else { panic!("missing native binding"); };
        let Func::Native { name, arity, f, .. } = &**func else { panic!("expected native dyad"); };
        assert!(*name == callee && *arity == 2 && Rc::ptr_eq(f, expected));
    };
    check(ADD, &add);
    check(MUL, &mul);
    core::mem::forget((add, mul));
}
