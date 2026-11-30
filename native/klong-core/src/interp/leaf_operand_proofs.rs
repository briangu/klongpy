//! Check the exact notional fixture's real evaluator leaves and fallback.
use super::*;

const SOURCE: &str = include_str!("../../../../tests/v2/programs/exact_notional.kg");

fn assert_integer(actual: Result<Value>, expected: crate::Int) {
    assert!(matches!(actual, Ok(Value::Int(n)) if n == expected));
}

#[test]
fn exact_step_leaves_keep_literals_labels_and_row_allocation() {
    let mut ip = Interp::new(
        Config {
            strict: 2,
            ..Config::default()
        },
        Box::new(NoHooks),
    );
    let parsed = parse::parse(
        SOURCE,
        "exact_notional.kg",
        &mut ip.syms,
        &mut None,
        2,
        512,
        None,
    )
    .unwrap();
    let tree = parsed.tree;
    let total = ip.syms.lookup("total").unwrap();
    let row = ip.syms.lookup("row").unwrap();
    let total_leaf = tree
        .nodes
        .iter()
        .position(|node| matches!(node, Node::Sym(s) if *s == total))
        .unwrap();
    let total_leaf = NodeId(total_leaf as u32);
    let mut indexes = Vec::new();
    let mut seed = None;
    for node in &tree.nodes {
        match node {
            Node::Dyad {
                op,
                l,
                r,
                missing: false,
            } if ip.syms.name(*op) == "@" => {
                assert!(matches!(tree.node(*l), Node::Sym(s) if *s == row));
                indexes.push((*l, *r));
            }
            Node::Adv { dyad: true, l, .. } => {
                assert!(seed.replace(*l).is_none());
            }
            _ => {}
        }
    }
    let seed = seed.unwrap();
    assert_eq!(indexes.len(), 2);
    indexes.sort_by_key(|&(_, node)| tree.span(node).unwrap().0);
    assert_ne!(seed, indexes[0].1);
    assert_ne!(seed, indexes[1].1);
    let packed = Value::ints(alloc::vec![37, -11]);
    let Value::Ints(expected_row) = &packed else {
        panic!("expected a packed row")
    };
    ip.bind_named_values(
        &[total.0, row.0],
        alloc::vec![Value::Int(-19), packed.clone()],
    )
    .unwrap();
    ip.open_frame(2, 0).unwrap();

    let _scope = ip.evaluation_state.enter(ip.cfg.max_nest, false);
    ip.stack_base = stack_here();
    ip.max_stack_seen = usize::MAX;
    ip.max_depth_seen = 1;
    // A deferred token distinguishes the already-checked fast path from the
    // evaluator wrapper. Use an isolated interpreter state for each test.
    crate::value::defer_memory();
    assert_integer(ip.eval_op(&tree, seed, false), 0);
    assert_integer(ip.eval_op(&tree, total_leaf, false), -19);
    for (expected_index, &(row_leaf, index_leaf)) in indexes.iter().enumerate() {
        assert!(matches!(ip.eval_op(&tree, row_leaf, false),
            Ok(Value::Ints(actual)) if Rc::ptr_eq(&actual, expected_row)));
        assert_integer(
            ip.eval_op(&tree, index_leaf, false),
            expected_index as crate::Int,
        );
    }
    assert!(matches!(crate::value::take_deferred(), Some(error) if error.kind == Kind::Memory));

    for (node, expected) in [
        (seed, 0),
        (indexes[0].1, 0),
        (indexes[1].1, 1),
        (total_leaf, -19),
    ] {
        ip.max_depth_seen = 0;
        assert_integer(ip.eval_op(&tree, node, false), expected);
        assert_eq!(ip.max_depth_seen, 1);
    }

    // Host processing disables the fast return and observes a single
    // forwarding of the original packed allocation.
    let calls = Rc::new(Cell::new(0));
    let observed = Rc::clone(&calls);
    let observed_row = Rc::clone(expected_row);
    ip.set_adopt(Some(Rc::new(move |_, value| {
        assert!(matches!(value, Value::Ints(row) if Rc::ptr_eq(row, &observed_row)));
        observed.set(observed.get() + 1);
        None
    })));
    assert!(matches!(ip.eval_op(&tree, indexes[0].0, true),
        Ok(Value::Ints(actual)) if Rc::ptr_eq(&actual, expected_row)));
    assert_eq!(calls.get(), 1);
    ip.set_adopt(None);

    // A failed fast lookup must reach normal evaluation to attach the
    // operand's source span and restore the depth on return.
    ip.slots[1].1 = None;
    let row_leaf = indexes[1].0;
    let error = ip.eval_op(&tree, row_leaf, false).err().unwrap();
    assert_eq!(error.kind, Kind::Name);
    assert_eq!(error.span, tree.span(row_leaf));
    assert_eq!(ip.depth, 0);
}
