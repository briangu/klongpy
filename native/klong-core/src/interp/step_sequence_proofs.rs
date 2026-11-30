//! Observe the single written exact call in a named step's installed frame.
use super::*;
use core::mem::ManuallyDrop;

const TOTAL: SymId = SymId(5);
const ROW: SymId = SymId(6);
const STATEMENT: NodeId = NodeId(1);

fn observe_step_statement(
    ip: &mut Interp,
    tree: &Rc<Tree>,
    node: NodeId,
    call: bool,
) -> Result<Value> {
    assert!(node == STATEMENT, "evaluate the stored statement node");
    assert!(call && ip.ticks == 0 && ip.frames.len() == 2 && ip.lex_base == 1 && ip.cur_mod == 0);
    assert_eq!(ip.local_slot(TOTAL), Some(1));
    assert_eq!(ip.local_slot(ROW), Some(2));
    assert_eq!(ip.local_slot(sym::DOT_F), Some(3));
    let Some(Value::Int(total)) = &ip.slots[1].1 else {
        panic!("the active total must be an integer")
    };
    assert!(matches!(&ip.slots[2].1, Some(Value::Ints(row)) if row.rank() == 1 && row.len() == 2));
    let Some(Value::Fn(function)) = &ip.slots[3].1 else {
        panic!("the installed .f must be the step")
    };
    assert!(
        matches!(&**function, Func::Code { tree: original, node: NodeId(2), .. } if Rc::ptr_eq(tree, original))
    );

    ip.ticks += 1;
    if ip.void {
        let err = Error::range("observed exact step overflow");
        ip.max_stack_seen = (&*err as *const crate::error::ErrorData) as usize;
        Err(err)
    } else {
        Ok(Value::Int(*total))
    }
}

#[cfg(feature = "host")]
fn unexpected_float_forward(
    _: &mut Interp,
    _: &Rc<Tree>,
    _: NodeId,
    _: bool,
    _: bool,
) -> Result<Value> {
    panic!("the last statement is a call, not a symbol forwarded to IPC")
}

#[kani::proof]
#[kani::stub(Interner::new, Interner::empty)]
#[kani::stub(Interp::eval_op, observe_step_statement)]
#[cfg_attr(
    feature = "host",
    kani::stub(Interp::eval_value, unexpected_float_forward)
)]
fn named_step_sequence_evaluates_one_statement_in_installed_frame() {
    let (outside, total, price, quantity): (crate::Int, crate::Int, crate::Int, crate::Int) =
        kani::any();
    let fail: bool = kani::any();
    let mut ip = ManuallyDrop::new(Interp::new(
        Config {
            strict: 2,
            ..Config::default()
        },
        Box::new(NoHooks),
    ));
    let ip = &mut *ip;
    let mut tree = Tree::new(None);
    let start: u32 = kani::any();
    kani::assume(start < 4);
    let stmts = Range { start, len: 1 };
    let empty = Range { start: 0, len: 0 };
    tree.nodes = alloc::vec![
        Node::Sym(SymId(4)),
        Node::Fn {
            a: NodeId(0),
            args: Range { start: 6, len: 2 },
            has_args: true,
            arity: 2,
            call: true,
            literal: false
        },
        Node::Body {
            stmts,
            locals: empty,
            params: Range { start: 4, len: 2 },
            has_params: true
        },
        Node::Sym(TOTAL),
        Node::Lit(Value::Int(1)),
    ];
    tree.extra = alloc::vec![0, 0, 0, 0, TOTAL.0, ROW.0, 3, 4];
    tree.extra[start as usize] = STATEMENT.0;
    let tree = ManuallyDrop::new(Rc::new(tree));
    let row = ManuallyDrop::new(Value::ints(alloc::vec![price, quantity]));
    let function = ManuallyDrop::new(Rc::new(Func::code(Rc::clone(&tree), NodeId(2))));
    ip.slots = alloc::vec![
        (TOTAL, Some(Value::Int(outside))),
        (TOTAL, Some(Value::Int(total))),
        (ROW, Some((*row).clone())),
        (sym::DOT_F, Some(Value::Fn(Rc::clone(&function)))),
    ];
    ip.shadow = alloc::vec![0; 7];
    ip.frames = alloc::vec![
        FrameRef::enter(&ip.slots[..1], &mut ip.shadow, 1, 1),
        FrameRef::enter(&ip.slots, &mut ip.shadow, 3, 2),
    ];
    ip.lex_base = 1;
    ip.void = fail;
    #[cfg(feature = "host")]
    {
        ip.ipc_float_reads = kani::any();
        ip.f32_floats = kani::any();
    }

    let result = ManuallyDrop::new(ip.eval_seq(&tree, stmts));
    assert!(ip.ticks == 1 && ip.cur_mod == 0 && ip.lex_base == 1 && ip.frames.len() == 2);
    assert!(matches!(
        ip.frames.as_slice(),
        [
            FrameRef {
                start: 0,
                len: 1,
                stamp: 1
            },
            FrameRef {
                start: 1,
                len: 3,
                stamp: 2
            },
        ]
    ));
    assert!(matches!(ip.shadow.as_slice(), [0, 0, 0, 1, 0, 2, 1]));
    assert!(matches!(ip.slots.as_slice(),
        [(TOTAL, Some(Value::Int(outer))), (TOTAL, Some(Value::Int(inner))), (ROW, Some(Value::Ints(active))), (sym::DOT_F, Some(Value::Fn(closure)))]
        if *outer == outside && *inner == total && Rc::ptr_eq(closure, &function) && matches!(&*row, Value::Ints(original) if Rc::ptr_eq(active, original))));
    match &*result {
        Ok(Value::Int(value)) => assert!(!fail && *value == total),
        Err(err) => assert!(
            fail && err.kind == Kind::Range
                && (&**err as *const crate::error::ErrorData) as usize == ip.max_stack_seen
        ),
        _ => panic!("the exact step's outcome changed kind"),
    }
}
